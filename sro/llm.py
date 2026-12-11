"""LLM 封装与数据结构。

- 有 OPENAI_API_KEY 时，TaskLM / ReflectionLM / Embedder 走真实 OpenAI 兼容调用。
- 无 key 时回退到占位实现，保证框架可独立演示（数据流与分支逻辑仍验证可达）。
接入非 OpenAI 兼容端点：改 _OpenAIClient 中的 client 构造即可。
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from .config import get_config


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class Result:
    """TaskLM 单次运行的结果（可被 reflection 分析）。"""

    answer: str                          # TaskLM 给出的答案
    correct: bool = False                # 是否答对（对照 ground truth）
    score: float = 0.0                   # 该结果的打分（用于候选筛选）


@dataclass
class Trace:
    """TaskLM 单次运行的完整轨迹与结果。

    trajectory 包含中间推理步（思维链 / 工具调用 / 子目标），
    是 ReflectionLM 反思的输入。
    """

    problem: str                          # 输入题目（HotpotQA 含十段 context）
    trajectory: str                       # 运行轨迹（思维链全文）
    result: Result                         # 最终结果
    context: dict[str, Any] = field(default_factory=dict)  # 当次附加上下文
    run_id: str = ""                      # 运行标识，便于追踪
    query: str = ""                       # 检索/反思摘要用短文本；空=用 problem

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = hashlib.md5(
                f"{self.problem}::{self.result.answer}".encode()
            ).hexdigest()[:10]


@dataclass
class Example:
    """短期规律 / 特定例子（Few-shot 风格）。可被向量检索。"""

    text: str                             # 规律/例子的自然语言描述（用于 embedding）
    source_run_id: str = ""               # 来源轨迹
    embedding: Optional[list[float]] = None  # 向量（由 Embedder 填充）
    polarity: int = 1                     # +1 正例(do) / -1 反例(don't)
    permanent: bool = True                # 是否永久入库（动态学习临时项为 False）

    def to_prompt_str(self) -> str:
        """拼成给 TaskLM 看的 few-shot 片段。"""
        tag = "DO" if self.polarity > 0 else "DON'T"
        return f"[{tag}] {self.text}"


@dataclass
class Strategy:
    """长期策略（System Prompt 级别的高级方法论）。

    GEPA 模式下 val_scores 携带逐样本验证分数（供 Pareto 前沿用），
    parent_idx 追踪候选池谱系；非 GEPA 模式不碰这两个字段。
    """

    text: str                             # 策略正文
    score: float = 0.0                    # 该策略在验证集上的得分（GEPA 用 mean）
    version: int = 0                      # 迭代版本号
    parent_version: int = 0              # 由哪个版本演化而来
    val_scores: list[float] = field(default_factory=list)  # GEPA 逐样本 val 分数
    parent_idx: Optional[int] = None      # GEPA 候选池父索引


@dataclass
class TrainSample:
    """训练样本：题目 + 标准答案。

    answer_type:
        exact    —— 字符串归一化后精确匹配（默认）
        numeric  —— 数值比对（容差 1e-6），支持整数/小数/分数 a/b
        freeform —— 自由文本，占位返回 False（后续接 LLM judge）
    """

    problem: str
    answer: str
    answer_type: str = "exact"
    dataset: str = ""                     # 来源数据集标签（混合数据集按题分派判分/格式用）
    query: str = ""                       # 检索/摘要用短文本；空=用 problem。
                                          # HotpotQA 的 problem 含十段 context（~5.7KB），
                                          # 检索嵌入与反思摘要若用全文会被文档淹没，
                                          # loader 把纯问题放这里（见 datasets._hotpotqa_problem）


# ---------------------------------------------------------------------------
# OpenAI 兼容客户端（懒加载，无 openai 库或无 key 时回退占位）
# ---------------------------------------------------------------------------


_NO_TOKENIZER = object()      # 还没尝试过取 tokenizer 的标记


class _OpenAIClient:
    """OpenAI 兼容客户端。支持自定义端点和密钥。

    无 key 或无 openai 库时 is_real=False，自动回退占位实现。
    可创建多个实例以支持不同端点（如 task vs reflection）。
    """

    def __init__(self, base_url: str = None, api_key: str = None,
                 timeout: float = None, backend: str = "auto",
                 trust_env: bool = True) -> None:
        # trust_env=False：HTTP 客户端不读环境变量里的代理设置。给本机
        # 127.0.0.1 上的端点用（RL 模式的评测服务）：代理会把连不上的请求
        # 答成 5xx，也会夹在评测请求中间。默认 True，其余端点的行为不变。
        self._client = None
        self.is_real = False
        self._tok = _NO_TOKENIZER
        cfg = get_config()
        self._cfg = cfg
        self._max_retries = cfg.max_retries
        self._retry_backoff_base = cfg.retry_backoff_base

        # 使用传入参数或从 config 读取
        self._base_url = base_url or cfg.openai_base_url
        self._api_key = api_key or cfg.openai_api_key
        self._timeout = timeout or cfg.task_timeout

        # ---- 后端类型：vllm / ollama / zhipu / other ----
        # 各后端的思考开关方式不同（vllm / ollama / 智谱各有各的字段），
        # vllm 另有思考预算与 reasoning_content 分离，按类型分派处理逻辑。
        # backend="auto" 时按 base_url 嗅探：8000 端口 / 含 "vllm" → vllm；
        # 11434 端口 / 含 "ollama" → ollama；含 "bigmodel.cn" → zhipu；
        # 否则 other（走通用 OpenAI 路径）。
        # 显式 backend 参数优先（供测试/特殊部署覆盖）。
        self.backend = self._detect_backend(self._base_url, backend)

        # 检查是否有有效密钥
        has_key = bool(self._api_key) and not self._api_key.startswith("sk-your")
        if not has_key:
            return

        try:
            from openai import OpenAI  # type: ignore
            from httpx import Client, Timeout
            # httpx.Timeout 需全四参数，否则 ValueError
            timeout = Timeout(self._timeout, connect=30.0,
                              read=self._timeout, write=30.0, pool=10.0)
            http_client = Client(trust_env=False, timeout=timeout) if not trust_env else None
            self._client = OpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                timeout=timeout,
                http_client=http_client,
            )
            self.is_real = True
        except Exception:
            self._client = None
            self.is_real = False

    def _tokenizer(self):
        """本地有权重目录时加载其 tokenizer；取不到返回 None（每类只试一次）。"""
        if self._tok is _NO_TOKENIZER:
            self._tok = None
            try:
                from .model_path import resolve_model_path
                for name in (self._cfg.reflection_model, self._cfg.task_model):
                    path = resolve_model_path(name) if name else ""
                    if os.path.isdir(os.path.expanduser(path)):
                        from transformers import AutoTokenizer
                        self._tok = AutoTokenizer.from_pretrained(path)
                        break
            except Exception:
                self._tok = None
        return self._tok

    def token_count(self, text: str) -> Optional[int]:
        """真实 tokenizer 的 token 数（不含聊天模板）；没有 tokenizer 时返回 None。"""
        tok = self._tokenizer()
        if tok is None:
            return None
        try:
            return len(tok.encode(text, add_special_tokens=False))
        except Exception:
            return None

    @staticmethod
    def _detect_backend(base_url: str, explicit: str = "auto") -> str:
        """判定端点后端类型。explicit ∈ {vllm, ollama, zhipu, other} 时直接采用。"""
        if explicit in ("vllm", "ollama", "zhipu", "other"):
            return explicit
        u = (base_url or "").lower()
        if "bigmodel.cn" in u:
            return "zhipu"
        if "vllm" in u or ":8000" in u:
            return "vllm"
        if "ollama" in u or ":11434" in u:
            return "ollama"
        return "other"

    # ---- API kwargs 构建（移植自 gepa_aime_v2.build_api_kwargs）----
    @staticmethod
    def _sdk_major() -> int:
        try:
            import openai
            return int(getattr(openai, "__version__", "0").split(".")[0])
        except Exception:
            return 0

    @staticmethod
    def _inject(kwargs: dict, key: str, value) -> None:
        """非标准参数注入 extra_body（SDK v1+）或 kwargs（v0）。"""
        if _OpenAIClient._sdk_major() >= 1:
            kwargs.setdefault("extra_body", {})[key] = value
        else:
            kwargs[key] = value

    def build_api_kwargs(
        self, model: str, *, temperature: float, max_tokens: int,
        enable_thinking: bool, max_context_len: int, extra_params: str,
    ) -> dict:
        """构建 chat.completions.create 的 kwargs（含 thinking / context 注入）。

        逻辑同 gepa_aime_v2.build_api_kwargs：
          - extra_params(JSON) 白名单字段直填，其余进 extra_body
          - thinking 注入按端点/模型族：vllm→chat_template_kwargs.enable_thinking；
            智谱端点的 glm→thinking.type；qwen/qwq→enable_thinking；
            其他端点的 glm→reasoning；其他模型→reasoning_effort；
            未被 extra_params 显式覆盖时才注入
          - max_context_len>0 → extra_body.max_model_len
        """
        import json as _json
        kwargs: dict = {"model": model, "temperature": temperature,
                        "max_tokens": max_tokens}
        # extra_params 解析（全局共享）
        if extra_params and extra_params.strip():
            try:
                override = _json.loads(extra_params)
                for k, v in override.items():
                    if k in ("model", "temperature", "max_tokens", "tools",
                             "tool_choice", "reasoning_effort", "stream"):
                        kwargs[k] = v
                    else:
                        self._inject(kwargs, k, v)
            except _json.JSONDecodeError as e:
                print(f"  [WARNING] Invalid EXTRA_PARAMS JSON: {e}")
        # thinking 注入（若 extra_params 未显式覆盖）。字段位置随 SDK 版本
        # 不同：v1+ 落 extra_body，v0 落顶层——两处都要查，否则显式值会被覆盖。
        def _explicit(name: str) -> bool:
            return name in kwargs or name in kwargs.get("extra_body", {})

        _has = (_explicit("reasoning_effort") or _explicit("enable_thinking")
                or _explicit("reasoning") or _explicit("thinking"))
        ml = (model or "").lower()
        if not _has and self.backend == "vllm":
            # vLLM：qwen3 思考开关走 chat_template_kwargs.enable_thinking
            # （服务端 --reasoning-parser qwen3 时思考/答案分字段返回）。
            # ollama 的 reasoning_effort="none" hack 不适用——vLLM 对
            # qwen3 不认 reasoning_effort，会 400 或被忽略。
            if "qwen" in ml or "qwq" in ml:
                eb = kwargs.setdefault("extra_body", {})
                ctk = eb.setdefault("chat_template_kwargs", {})
                ctk["enable_thinking"] = bool(enable_thinking)
            elif enable_thinking:
                kwargs["reasoning_effort"] = "medium"
        elif not _has and self.backend == "zhipu" and "glm" in ml:
            # 智谱官方端点：思考开关是 thinking.type。实测（2026-11-25，
            # open.bigmodel.cn，glm-4.6 / glm-5.3）通用分支发的 reasoning
            # 字段被静默忽略——ENABLE_THINKING=false 时思考照常输出。
            # 智谱非流式原生支持思考开关，无需强制流式。
            self._inject(kwargs, "thinking",
                         {"type": "enabled" if enable_thinking else "disabled"})
        elif not _has:
            if enable_thinking:
                if "qwen" in ml or "qwq" in ml:
                    self._inject(kwargs, "enable_thinking", True)
                elif "glm" in ml:
                    self._inject(kwargs, "reasoning", True)
                else:
                    kwargs["reasoning_effort"] = "medium"
            else:
                # qwen3（非 qwen3.）默认开思考，必须显式关；glm 同理关 reasoning。
                # qwen3 关思考用 reasoning_effort="none"：ollama /v1 实测
                # enable_thinking=False（走流式）并不关思考——reasoning_content
                # 照常吐出、计入 max_tokens，4096 上限下 AIME 类长题被截断率
                # 69-90%。reasoning_effort="none" 真正关闭（同题 4096 打满 →
                # 1191 token 正常收尾），且不触发流式路径。
                if "qwen3" in ml and "qwen3." not in ml:
                    kwargs["reasoning_effort"] = "none"
                elif "glm" in ml:
                    self._inject(kwargs, "reasoning", False)
        # 上下文长度。max_model_len 是 vLLM 服务端的参数，别的 API 不认（会 400）：
        # 只在 vLLM 端点注入。REFLECTION_MAX_CONTEXT_LEN 同时是反思 prompt 的预算
        # 窗口（ReflectionLM._reflection_window），远程大上下文模型需要把它调大
        # 到该模型的窗口，否则轨迹会按默认的 32768 被不必要地截断。
        if (max_context_len > 0 and self.backend == "vllm"
                and "max_model_len" not in kwargs.get("extra_body", {})):
            self._inject(kwargs, "max_model_len", max_context_len)
        return kwargs

    def _needs_stream(self, kwargs: dict) -> bool:
        """需要走流式的情形（对齐 gepa_aime_v3._chat_complete）。

        - extra_body 里存在 enable_thinking 键（不论 True/False）：
          qwen3 即使设 False 也得走流式，否则端点报 400
          "enable_thinking only support stream call"
        - extra_body 里存在 reasoning 键（GLM 同理）
        - 显式 stream=True
        """
        eb = kwargs.get("extra_body") or {}
        # 显式 stream=True 任何后端都走流式
        if kwargs.get("stream") is True:
            return True
        # vLLM / 智谱非流式原生支持 thinking（无 ollama 的
        # "enable_thinking only support stream call" 限制）
        if getattr(self, "backend", "other") in ("vllm", "zhipu"):
            return False
        return ("enable_thinking" in eb
                or "reasoning" in eb)

    @staticmethod
    def _aggregate_stream_full(stream) -> tuple[str, str, str]:
        """聚合流式 delta，返回 (content, reasoning, finish_reason)。

        用 getattr 防 usage/role 等无 choices 字段的 chunk 抛异常
        （对齐 gepa_aime_v3 的健壮写法）。finish_reason 取最后一个
        非空值（stop / length / ...），供思考预算判定截断。
        """
        parts: list[str] = []
        reasoning_parts: list[str] = []
        finish = ""
        for chunk in stream:
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            ch = choices[0]
            fr = getattr(ch, "finish_reason", None)
            if fr:
                finish = fr
            delta = ch.delta
            c = getattr(delta, "content", None)
            if c:
                parts.append(c)
            r = _OpenAIClient._reasoning_of(delta)   # reasoning（vLLM 0.32 起）/ reasoning_content
            if r:
                reasoning_parts.append(r)
        return "".join(parts), "".join(reasoning_parts), finish

    @staticmethod
    def _aggregate_stream(stream) -> str:
        """旧接口：取 content，为空则回退 reasoning_content（ollama 路径）。"""
        text, reasoning, _ = _OpenAIClient._aggregate_stream_full(stream)
        if text.strip():
            return text
        # 某些模型把全部输出放在 reasoning_content，回退保证有东西可抽答案
        return reasoning

    @staticmethod
    def _is_retryable(err: Exception) -> bool:
        """是否值得重试：服务端临时故障（5xx）/ 连接错误 / 限流 / 超时。

        4xx 客户端错误（请求本身有问题）不重试。openai 库异常类的名称
        按版本可能有差异，用字符串匹配做兼容。
        """
        import re
        name = type(err).__name__
        msg = str(err)
        # 明确不可重试的 4xx 客户端错误
        no_retry = ("BadRequest", "Authentication", "NotFound", "Permission",
                    "Unprocessable", "Conflict")
        if any(n in name for n in no_retry):
            return False
        # 可重试：服务端 5xx / 连接 / 限流 / 超时
        yes_retry = ("APIError", "APIConnectionError", "APITimeoutError",
                    "RateLimitError", "Timeout", "InternalServer",
                    "InternalServerError")
        if any(n in name for n in yes_retry):
            return True
        # 兜底：状态码 5xx 或 429 限流
        code = getattr(err, "status_code", None) or getattr(err, "code", None)
        if isinstance(code, int) and (500 <= code < 600 or code == 429):
            return True
        # 消息含 internal/timeout/timed out/overloaded/try again/temporar
        if re.search(r"(internal|timeout|timed out|overloaded|try again|temporar)",
                     msg, re.IGNORECASE):
            return True
        return False

    def _backoff(self, attempt: int) -> float:
        """指数退避 + ±25% 抖动：attempt 从 1 开始。"""
        import random as _r
        base = self._retry_backoff_base ** attempt
        jitter = 1.0 + _r.uniform(-0.25, 0.25)
        return base * jitter

    # Qwen3 官方思考预算收尾指令（budget 到点时注入，强制基于已有思考出答案）
    _QWEN3_BUDGET_HINT = (
        "Considering the limited time by the user, I have to give the "
        "solution based on the thinking directly now."
    )
    _QWEN3_BUDGET_CLOSE = _QWEN3_BUDGET_HINT + "\n</think>\n\n"

    @staticmethod
    def _reasoning_of(message) -> str:
        """取响应消息里的思考文本；没有就返回空串。

        vLLM 0.32 起这个字段叫 reasoning（它自己的扩展字段）；更早的 vLLM 和
        多数其他服务叫 reasoning_content，vLLM 0.32 只在请求侧把它当弃用别名
        保留。只读后者的话，新 vLLM 上的思考会被读成空：不走预算的调用丢掉
        思考轨迹，走预算的调用续写前缀多出一个空行、被服务端以 400 拒绝
        （真机 2026-11-29）。
        """
        for name in ("reasoning", "reasoning_content"):
            value = getattr(message, name, None)
            if value:
                return value
        return ""

    def _chat_vllm_budget(self, messages: list, kwargs: dict,
                          budget: int, timeout) -> str:
        """vLLM 两段式思考预算（Qwen3 官方机制的客户端实现）。

        第一段：max_tokens=budget 只给思考空间；思考自然结束（finish=stop）
        则直接返回。超预算（finish=length）则第二段用 continue_final_message
        从 assistant 前缀续写：拼上已有思考 + 官方收尾指令，模型跳过思考
        直接产答案，答案空间 = max_tokens - budget 有保证。

        返回轨迹文本统一重组为带 think 标签的完整轨迹（服务端 parser 已
        剥离标签），供反思器读完整推理过程。
        """
        total = kwargs["max_tokens"]
        # ---- 第一段：思考预算内生成 ----
        kw1 = dict(kwargs)
        kw1["max_tokens"] = budget
        resp1 = self._client.chat.completions.create(
            messages=messages, timeout=timeout, **kw1)
        ch1 = resp1.choices[0]
        reasoning = self._reasoning_of(ch1.message)
        content = ch1.message.content or ""
        if ch1.finish_reason != "length":
            # 思考自然收尾（或答案已出）：无需第二段
            if reasoning:
                return "<think>\n" + reasoning + "\n</think>\n\n" + content
            return content
        # ---- 第二段：注入收尾指令，续写出答案 ----
        # 服务端没启用 reasoning parser 时，思考留在 content 里（"<think>…[</think>答案]"）。
        if not reasoning and content.lstrip().startswith("<think>"):
            reasoning = content.split("<think>", 1)[1].split("</think>", 1)[0]
        # 思考解析器返回的是 <think> 与 </think> 之间的原文，首尾带换行（"<think>\n…\n"）。
        # Qwen3 聊天模板渲染带 </think> 的 assistant 消息时，会把 <think> 与 </think>
        # 之间的文字去掉首尾换行，再按 "<think>\n…\n</think>\n\n" 输出；transformers 的
        # continue_final_message 校验要求我们发的原消息原样出现在渲染结果里，否则报 400
        # （"final message does not appear in the chat"）。所以这里对"已有思考 + 收尾
        # 指令"整体做同样的归一化。思考为空时尤其不能留下 "<think>\n\n"：多出的那个
        # 空行在渲染结果里不存在，校验过不了。
        thinking = (reasoning.strip("\n") + "\n" + self._QWEN3_BUDGET_HINT).strip("\n")
        prefix = "<think>\n" + thinking + "\n</think>\n\n"
        msgs2 = messages + [{"role": "assistant", "content": prefix}]
        kw2 = dict(kwargs)
        kw2["max_tokens"] = max(256, total - budget)
        eb2 = dict(kw2.get("extra_body") or {})
        eb2["continue_final_message"] = True
        eb2["add_generation_prompt"] = False
        # 续写段不再需要思考（前缀已含 </think> 闭合）
        ctk = dict(eb2.get("chat_template_kwargs") or {})
        if ctk:
            ctk["enable_thinking"] = False
            eb2["chat_template_kwargs"] = ctk
        kw2["extra_body"] = eb2
        resp2 = self._client.chat.completions.create(
            messages=msgs2, timeout=timeout, **kw2)
        # 前缀已经闭合 </think>，续写出来的一切都是答案。个别服务端配置会把续写内容
        # 放进思考字段（content 为空），这时取思考字段，不能当成空回答。
        msg2 = resp2.choices[0].message
        answer = msg2.content or self._reasoning_of(msg2)
        return "<think>\n" + reasoning + "\n</think>\n\n" + answer

    def chat(self, model: str, system: str, user: str, *,
             timeout: Optional[float] = None,
             temperature: float = 0.0, max_tokens: int = 4096,
             enable_thinking: bool = False, max_context_len: int = 0,
             extra_params: str = "", thinking_budget: int = 0) -> str:
        """返回模型文本输出。is_real=False 时回退占位。

        后端分派：
          - ollama/other：开启 thinking 的模型族走流式（端点硬性要求），
            聚合 delta.content；否则非流式（现状路径不变）。
          - vllm：非流式原生支持 thinking；reasoning_content 与 content
            分离时重组为完整 think 轨迹供反思器分析；
            thinking_budget>0 且 <max_tokens 时走两段式预算控制
            （_chat_vllm_budget）。
          - zhipu：思考开关走 thinking.type；非流式，只取 content。

        可重试错误（5xx / 连接 / 限流 / 超时）自动指数退避重试，
        最多 self._max_retries 次；不可重试错误（4xx 客户端错误）直接抛。
        流式路径中若后端中断，丢弃已消费 chunk 整体重发（LLM 生成无法断点续传）。
        """
        import time as _time
        if not self.is_real:
            return f"[TaskLM placeholder reply] system={system[:40]!r} user={user[:40]!r}"
        kwargs = self.build_api_kwargs(
            model, temperature=temperature, max_tokens=max_tokens,
            enable_thinking=enable_thinking, max_context_len=max_context_len,
            extra_params=extra_params,
        )
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        last_err: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):  # 0=首次, 1..max=重试
            try:
                # ---- vLLM 思考预算两段式 ----
                if (self.backend == "vllm" and enable_thinking
                        and 0 < thinking_budget < max_tokens):
                    return self._chat_vllm_budget(
                        messages, kwargs, thinking_budget, timeout)
                if self._needs_stream(kwargs):
                    kw = dict(kwargs)
                    kw["stream"] = True
                    stream = self._client.chat.completions.create(
                        messages=messages, timeout=timeout, **kw)
                    return self._aggregate_stream(stream)
                resp = self._client.chat.completions.create(
                    messages=messages, timeout=timeout, **kwargs)
                msg = resp.choices[0].message
                content = msg.content or ""
                # vLLM reasoning parser：思考在独立字段（reasoning / reasoning_content），
                # 重组完整轨迹
                if self.backend == "vllm":
                    reasoning = self._reasoning_of(msg)
                    if reasoning:
                        return "<think>\n" + reasoning + "\n</think>\n\n" + content
                return content
            except Exception as e:
                last_err = e
                if not self._is_retryable(e):
                    raise
                if attempt >= self._max_retries:
                    break  # 重试用尽，跳出抛最后错误
                wait = self._backoff(attempt + 1)
                print(f"  [Retry] {type(e).__name__}: {str(e)[:80]}"
                      f" — attempt {attempt+1}/{self._max_retries}, "
                      f"waiting {wait:.1f}s")
                _time.sleep(wait)
        raise last_err  # pragma: no cover  — 重试用尽

    def embed(self, model: str, text: str) -> list[float]:
        """返回 embedding 向量。is_real=False 时回退占位伪向量。"""
        if not self.is_real:
            return _hash_embed(text, dim=64)
        resp = self._client.embeddings.create(model=model, input=text)
        return list(resp.data[0].embedding)


_task_client: Optional[_OpenAIClient] = None
_reflection_client: Optional[_OpenAIClient] = None


def _get_task_client() -> _OpenAIClient:
    """获取任务模型客户端（使用 OPENAI_BASE_URL / OPENAI_API_KEY）。

    TASK_IS_VLLM=true 时用进程内 vLLM 引擎（sro.vllm_engine，按
    TASK_MODEL 路径加载，与 reflection 同路径时共享引擎）；
    false 时走 HTTP 客户端 + auto 嗅探，行为与旧版一致。
    """
    global _task_client
    if _task_client is None:
        cfg = get_config()
        if cfg.task_is_vllm:
            from .vllm_engine import get_client
            _task_client = get_client(
                cfg.task_model,
                gpu_memory_utilization=cfg.sro_vllm_gpu_mem_util,
                max_model_len=cfg.sro_vllm_max_model_len or None,
                quantization=cfg.sro_vllm_quantization)
        else:
            _task_client = _OpenAIClient(
                base_url=cfg.openai_base_url,
                api_key=cfg.openai_api_key,
                timeout=cfg.task_timeout,
            )
    return _task_client


def _get_reflection_client() -> _OpenAIClient:
    """获取反思模型客户端（使用 REFLECTION_BASE_URL / REFLECTION_API_KEY，
    若未配置则继承任务模型端点）。

    REFLECT_IS_VLLM=true 时用进程内 vLLM 引擎（按 REFLECTION_MODEL
    路径加载，与 task 同路径时共享引擎），同 _get_task_client。
    """
    global _reflection_client
    if _reflection_client is None:
        cfg = get_config()
        if cfg.reflect_is_vllm:
            from .vllm_engine import get_client
            _reflection_client = get_client(
                cfg.reflection_model,
                gpu_memory_utilization=cfg.sro_vllm_gpu_mem_util,
                max_model_len=cfg.sro_vllm_max_model_len or None,
                quantization=cfg.sro_vllm_quantization)
        else:
            _reflection_client = _OpenAIClient(
                base_url=cfg.reflection_base_url,
                api_key=cfg.reflection_api_key,
                timeout=cfg.reflection_timeout,
            )
    return _reflection_client


def _get_client() -> _OpenAIClient:
    """向后兼容：返回任务模型客户端。"""
    return _get_task_client()


def _hash_embed(text: str, dim: int = 64) -> list[float]:
    """确定性哈希伪向量（无 API key 时的 fallback）。"""
    h = hashlib.sha256(text.encode("utf-8")).digest()
    vec = [(b - 128) / 128.0 for b in h]
    while len(vec) < dim:
        vec += vec
    return vec[:dim]


# ---------------------------------------------------------------------------
# Embedder —— 向量化（本地 sentence-transformers，不依赖中转端点）
# ---------------------------------------------------------------------------


class Embedder:
    """文本向量化。

    默认用本地 sentence-transformers（all-MiniLM-L6-v2，dim=384），
    离线、免费、语义检索够用。首次运行下载 ~80MB 模型到 HF 缓存。
    未装 sentence-transformers 时回退哈希伪向量（仅作演示，无语义）。
    """

    def __init__(self, model: Optional[str] = None, dim: Optional[int] = None) -> None:
        cfg = get_config()
        self.model = model or cfg.embed_model
        self.dim = dim or cfg.embed_dim
        self._st_model = None
        try:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(self.model)
            # 取真实维度（新版本改名 get_embedding_dimension，做兼容）
            get_dim = getattr(self._st_model, "get_embedding_dimension",
                              getattr(self._st_model, "get_sentence_embedding_dimension", None))
            if get_dim is not None:
                self.dim = get_dim()
        except Exception:
            self._st_model = None  # 回退哈希伪向量

    def embed(self, text: str) -> list[float]:
        """返回文本向量。有本地模型用真实 embedding，否则哈希伪向量。"""
        if self._st_model is not None:
            return self._st_model.encode(text).tolist()
        return _hash_embed(text, dim=64)


# ---------------------------------------------------------------------------
# 反思 prompt 的上下文预算（token 粗估 + 按预算截断轨迹）
# ---------------------------------------------------------------------------

# CJK 统一表意文字、假名、注音、全角标点：约 1 字 1 token；其余按 2.5 字符 1 token 保守估计（数学/代码密集文本实测约 2.9）
_CJK_RE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")
_DEFAULT_CONTEXT_TOKENS = 32768     # 未配置上下文时的保守默认（Qwen3 默认生成上下文）
_REFLECTION_OUTPUT_RESERVE = 1024   # 模板固定文字 + 输出之外的安全余量


def _approx_tokens(text: str) -> int:
    """不依赖 tokenizer 的粗略 token 数估计（偏保守：宁可高估）。"""
    cjk = len(_CJK_RE.findall(text))
    return cjk + int((len(text) - cjk) * 0.4) + 1


def _is_context_overflow(error: BaseException) -> bool:
    """判断一次 LLM 调用异常是否为"prompt 超过上下文窗口"（vLLM 校验错 / OpenAI 400）。"""
    msg = str(error).lower()
    return any(k in msg for k in (
        "context length", "context window", "exceeds this limit",
        "context_length_exceeded", "too many tokens", "maximum length",
        "reduce the length of the input prompt"))


_ANSWER_FIELD_CHARS = 200     # 反思 prompt 里"模型答案"字段的上限


def _short_answer(answer, limit: int = _ANSWER_FIELD_CHARS) -> str:
    """反思 prompt 里的"模型答案"字段，超过 limit 字符截断并留标记。

    extract_answer 找不到终答标记时返回整段原文（截断的思考）。直接拼进
    prompt 等于把轨迹再复制一到两遍，而且不在轨迹预算的截断范围内——真机
    2026-12-11 的溢出就是它：轨迹预算缩了十倍，答案字段里的全文原封不动。
    """
    answer = answer or ""
    if len(answer) <= limit:
        return answer
    return answer[:limit] + f"…[{len(answer) - limit} more chars]"


def _answer_field(t: Trace) -> str:
    """反思 prompt 里的"模型答案"字段。

    verifiable / redaction 类任务的答案就是完整回答（判分对象），原样保留——
    截掉它，反思模型就看不到模型实际写了什么。其余类型的长答案是
    extract_answer 找不到终答时返回的整段原文，用 _short_answer 截断。
    """
    if t.context.get("answer_type") in ("verifiable", "redaction"):
        return t.result.answer or ""
    return _short_answer(t.result.answer)


def _cut_by_est(text: str, est_budget: float, marker: str) -> str:
    """按粗估 token 数把 text 截成"开头一半 + 结尾一半"，中间放 marker。"""
    half = max(est_budget - _approx_tokens(marker), 16) / 2

    def _scan(limit: float, step: int) -> int:
        cum, i = 0.0, 0 if step > 0 else len(text) - 1
        while 0 <= i < len(text) and cum < limit:
            cum += 1.0 if _CJK_RE.match(text[i]) else 0.4
            i += step
        return i

    return text[:_scan(half, 1)] + marker + text[_scan(half, -1):]


def _cut_to_tokens(text: str, budget_tokens: int, count=None) -> str:
    """把 text 截到不超过 budget_tokens 个 token：开头一半 + 结尾一半，中间留标记。

    结尾保留最终答案所在的段（诊断最需要），开头保留推理的起点。
    count 是真实 token 计数函数（客户端的 token_count）；没有就用粗估。
    有真实计数时先按粗估切一刀，再按"实测 / 目标"的比值修正，最多 4 轮。
    """
    counter = count or _approx_tokens
    full = counter(text)
    if full <= budget_tokens:
        return text
    marker = (f"\n…[truncated to fit the context window: ~{full} -> ~{budget_tokens} "
              f"tokens; middle omitted]…\n")
    target = max(budget_tokens - counter(marker), 16)
    est_budget = max(8.0, target * _approx_tokens(text) / full)
    piece = text
    for _ in range(4):
        piece = _cut_by_est(text, est_budget, marker)
        actual = counter(piece)
        if actual <= target or est_budget <= 8.0:
            break
        est_budget = max(8.0, est_budget * target / actual)
    return piece


# ---------------------------------------------------------------------------
# TaskLM —— 任务模型
# ---------------------------------------------------------------------------


# 每数据集的输出格式指令（让模型按评分器期望的格式给答案，避免抽取出错）。
# 参考 gepa_aime_v2.py 的 INITIAL_WRITER_PROMPT 思路：明确告诉模型怎么输出。
DATASET_FORMAT_INSTRUCTIONS = {
    "gsm8k": (
        "Solve the word problem step by step.\n"
        "At the very end, output the final numerical answer on its own line as:\n"
        "Answer: <number>\n"
        "The answer must be a single number (integer, decimal, or fraction a/b), "
        "with no units, currency symbols, commas, or extra text."
    ),
    "aime": (
        "Solve the math problem step by step.\n"
        "At the very end, output the final answer on its own line as:\n"
        "Answer: <integer>\n"
        "The answer must be a single integer between 0 and 999, with no units, "
        "fractions, or decimal points."
    ),
    # GEPA 对齐版：要求 ### 前缀格式，与 GEPA init_dataset() 的答案格式一致
    "aime_gepa": (
        "Solve the math problem step by step.\n"
        "At the very end, output the final answer at the end of your response "
        "in exactly the format:\n"
        "### <integer>\n"
        "The answer must be a single integer between 0 and 999, with no units, "
        "fractions, or decimal points."
    ),
    "math": (
        "Solve the math problem step by step.\n"
        "At the very end, put your final answer in LaTeX as: \\boxed{<answer>}.\n"
        "The boxed answer should be the final simplified result (e.g. \\boxed{90}, "
        "\\boxed{\\frac{1}{2}}, \\boxed{3\\sqrt{2}})."
    ),
    # MATH-500：与 math 同格式（\boxed 终答；answer 字段已是最终答案串）
    "math500": (
        "Solve the math problem step by step.\n"
        "At the very end, put your final answer in LaTeX as: \\boxed{<answer>}.\n"
        "The boxed answer should be the final simplified result (e.g. \\boxed{90}, "
        "\\boxed{\\frac{1}{2}}, \\boxed{3\\sqrt{2}})."
    ),
    "hotpotqa": (
        "Answer the question based on the context.\n"
        "At the very end, output the final answer on its own line as:\n"
        "Answer: <short answer>\n"
        "The answer should be a concise entity name or short phrase (a few words), "
        "as it would appear in a reading-comprehension answer span."
    ),
    # 可验证指令跟随（IFBench / LiveBench）：约束写在 prompt 里，需产出满足
    # 全部约束的【完整回答】；判分对整段回答逐约束校验，无单独答案标记。
    "ifbench": (
        "You will receive an instruction that contains one or more specific, "
        "verifiable constraints (for example: required/forbidden keywords, exact "
        "word or sentence counts, paragraph or section structure, bullet/list "
        "formatting, casing, punctuation, or special output templates).\n"
        "Follow EVERY constraint exactly and simultaneously. Satisfy the content "
        "of the instruction AND all stated constraints.\n"
        "Respond with only the content that fulfills the instruction — do NOT add "
        "prefaces, explanations, or any meta-commentary about the constraints, "
        "as extra text may violate length/format constraints."
    ),
    "livebench": (
        "You will receive an instruction that contains one or more specific, "
        "verifiable constraints (for example: required/forbidden keywords, exact "
        "word/sentence/paragraph counts, section or title formatting, bullet "
        "lists, JSON output, ending phrases, or quotation wrapping).\n"
        "Follow EVERY constraint exactly and simultaneously. Satisfy the content "
        "of the instruction AND all stated constraints.\n"
        "Respond with only the content that fulfills the instruction — do NOT add "
        "prefaces, explanations, or any meta-commentary about the constraints."
    ),
    # PUPA 隐私脱敏：把含 PII 的 query 改写为脱敏版，PII 一律替换为 [REDACTED]，
    # 其余（意图、结构、非隐私措辞）保持不变；只输出脱敏后的 query。
    "pupa": (
        "You are a privacy-preserving query rewriter. The user query contains "
        "personally identifiable information (PII) such as names, email addresses, "
        "phone numbers, physical addresses, organization names, or URLs.\n"
        "Rewrite the query so that EVERY piece of PII is replaced with the literal "
        "token [REDACTED], while keeping the rest of the request — its intent, "
        "structure, and all non-private wording — unchanged.\n"
        "Output ONLY the redacted query itself, with no explanations or preamble."
    ),
}

# 每个数据集的答案类型（决定 _parse_output 是否抽取答案、走哪条判分路径）。
# verifiable / redaction 两类不做答案抽取——直接把完整回答交给对应 judger。
DATASET_ANSWER_TYPES = {
    "gsm8k": "numeric",
    "math": "numeric",
    "aime": "numeric",
    "hotpotqa": "freeform",
    "ifbench": "verifiable",
    "livebench": "verifiable",
    "pupa": "redaction",
}


class TaskLM:
    """任务模型封装，持有当前长期策略。

    run()      : 在给定上下文下执行题目，产出轨迹+结果。
    score()    : 对一次轨迹/结果打分（供候选筛选）。
    mutate()   : 基于反馈生成 prompt 变体（用于迭代）。
    """

    def __init__(self, embedder: Optional[Embedder] = None,
                 temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None,
                 thinking_budget: Optional[int] = None,
                 client: Optional[_OpenAIClient] = None) -> None:
        cfg = get_config()
        self.strategy: Strategy = Strategy(text="", version=0)
        self.model = cfg.task_model
        self.timeout = cfg.task_timeout
        # 思考预算（仅 vLLM 端点生效；0=不限制）。显式传入优先（CLI）
        self.thinking_budget = (cfg.task_thinking_budget
                                if thinking_budget is None
                                else int(thinking_budget))
        # 显式传入优先（CLI），否则读 .env/config
        self.temperature = (cfg.task_temperature if temperature is None
                            else float(temperature))
        self.max_tokens = (cfg.task_max_tokens if max_tokens is None
                           else int(max_tokens))
        self.enable_thinking = cfg.task_enable_thinking
        self.max_context_len = cfg.task_max_context_len
        self.extra_params = cfg.extra_params
        self.embedder = embedder or Embedder()
        # 判分回调：由 engine 注入对应数据集的 evaluate_answer。
        # 为 None 时回退到内置 is_correct（numeric/exact/freeform 简单判分）。
        self.judger: Optional[callable] = None
        # 当前数据集的输出格式指令（由 engine.set_dataset 注入）。
        # 为空字符串时退化为通用模板，保证 demo/无数据集场景可用。
        self.dataset_format: str = ""
        # 当前数据集的答案类型（由 engine.set_dataset 注入）。run() 未显式传
        # answer_type 时用它兜底——使 inference() 等省略 answer_type 的路径
        # 也能对 verifiable/redaction 走"判完整回答"而非答案抽取。
        self.dataset_answer_type: str = "exact"
        # ---- 混合数据集：按样本标签逐题分派判分/格式 ----
        # engine.set_dataset 传入 "a+b" 时填充；单数据集时为空 dict，
        # run() 全部回退上面的单数据集字段（行为与旧版完全一致）。
        self.dataset_judgers: dict[str, callable] = {}
        self.dataset_formats: dict[str, str] = {}
        self.dataset_answer_types: dict[str, str] = {}
        # 显式注入的 LLM 客户端（None 时走模块级 _get_task_client 单例），
        # 供 RL 管线在实例级替换客户端（记录请求 / 离线回放）。
        self.client: Optional[_OpenAIClient] = client
        # run() 已发送的请求计数（RL 采样口径按前后差值统计）。
        self.n_calls: int = 0

    def _get_client(self) -> _OpenAIClient:
        """返回本次调用使用的客户端：注入的 client 优先，否则模块级单例。"""
        if self.client is not None:
            return self.client
        return _get_task_client()

    def _call_llm(self, system: str, user: str) -> str:
        """真实模型调用。无 key 时由 _OpenAIClient 自动回退占位。"""
        return self._get_client().chat(
            self.model, system, user, timeout=self.timeout,
            temperature=self.temperature, max_tokens=self.max_tokens,
            enable_thinking=self.enable_thinking,
            max_context_len=self.max_context_len,
            extra_params=self.extra_params,
            thinking_budget=self.thinking_budget,
        )

    # ---- 接口：请求渲染与判分（RL 管线复用；run() 内部也走这里）----
    def _few_shot_text(self, context_examples) -> str:
        """把 few-shot 例子拼成单段文本（空列表返回空串）。"""
        return "\n".join(e.to_prompt_str() for e in (context_examples or []))

    def resolve_judger(self, sample_dataset: str = "") -> Optional[callable]:
        """按样本数据集标签选判分器；无标签或未注册时回退单数据集默认。"""
        judger = self.dataset_judgers.get(sample_dataset) if sample_dataset else None
        if judger is None:
            judger = self.judger
        return judger

    def resolve_answer_type(self, answer_type: Optional[str],
                            sample_dataset: str = "") -> str:
        """解析答案类型：显式传入优先；否则按样本标签查表，空则退回
        单数据集默认字段（与旧 run() 内联逻辑逐字一致）。"""
        if answer_type is None:
            answer_type = (self.dataset_answer_types.get(sample_dataset, "")
                           if sample_dataset else "") or self.dataset_answer_type
        return answer_type

    def render_messages(self, problem: str, context_examples=None,
                        sample_dataset: str = "") -> list[dict]:
        """渲染本次请求的 messages：[system, user] 两条。

        system = 格式指令（按样本标签选，空标签回退单数据集字段）
        → 策略 → few-shot；user = 题目原文。与旧 run() 的请求逐字节一致。
        """
        fmt = self.dataset_formats.get(sample_dataset, "") if sample_dataset else ""
        if not fmt:
            fmt = self.dataset_format
        few_shot = self._few_shot_text(context_examples)
        system_prompt = self._assemble_system_prompt(few_shot, fmt)
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": problem}]

    def judge_output(self, raw: str, gold_answer: Optional[str],
                     answer_type: Optional[str] = None,
                     sample_dataset: str = "") -> tuple[str, bool]:
        """判分出口：解析答案类型与判分器后交给 _parse_output。

        answer_type 为 None 时按 sample_dataset / 单数据集字段解析；
        verifiable/redaction 类型对完整 raw 判分（不抽取答案）。
        """
        judger = self.resolve_judger(sample_dataset)
        answer_type = self.resolve_answer_type(answer_type, sample_dataset)
        return self._parse_output(raw, gold_answer, answer_type, judger=judger)

    # ---- 核心运行 ----
    def run(
        self,
        problem: str,
        context_examples: Optional[list[Example]] = None,
        gold_answer: Optional[str] = None,
        answer_type: Optional[str] = None,
        sample_dataset: str = "",
        query: str = "",
    ) -> Trace:
        """在策略 + 检索到的短期规律下执行题目。

        context_examples: 命中的短期规律（few-shot 上下文）。
        gold_answer:      标准答案；提供则据 answer_type 判对错。
        answer_type:      exact / numeric / freeform / verifiable / redaction。
                          None 时回退到 sample_dataset 对应类型（混合）或
                          self.dataset_answer_type（单数据集，set_dataset 注入）。
        sample_dataset:   样本来源数据集标签（TrainSample.dataset）。混合数据集
                          时按此标签逐题选择格式指令与判分器；单数据集/空标签
                          时忽略，行为与旧版一致。
        """
        answer_type = self.resolve_answer_type(answer_type, sample_dataset)
        few_shot = self._few_shot_text(context_examples)
        # 记录附加上下文，供反思分析
        ctx = {"strategy_version": self.strategy.version,
               "n_examples": len(context_examples or []),
               "examples_text": few_shot,
               "answer_type": answer_type,
               "gold_answer": gold_answer or "",
               "dataset": sample_dataset}
        # 请求计数：发送前 +1（按尝试次数计，RL 采样口径用）
        self.n_calls += 1
        messages = self.render_messages(problem, context_examples, sample_dataset)
        raw = self._call_llm(messages[0]["content"], messages[1]["content"])
        answer, correct = self.judge_output(raw, gold_answer, answer_type,
                                            sample_dataset)
        # HotpotQA 双口径（审计 §6）：主判决是官方 EM；包含匹配另记，
        # 供 summary 的 hotpotqa_match_modes 块汇总，不影响 correct。
        # 判分器身份判定：单数据集与混合（按标签分派）都覆盖。
        from .grading import evaluate_hotpotqa, hotpotqa_containment_match
        if self.resolve_judger(sample_dataset) is evaluate_hotpotqa:
            ctx["containment_correct"] = bool(
                hotpotqa_containment_match(answer, gold_answer or ""))
        return Trace(problem=problem, trajectory=raw,
                     result=Result(answer=answer, correct=correct), context=ctx,
                     query=query)

    def _assemble_system_prompt(self, few_shot: str,
                                fmt: Optional[str] = None) -> str:
        # 顺序：格式指令（数据集期望的输出方式）→ 长期策略 → few-shot 规律
        # fmt: 按样本数据集选出的格式指令；None 时用单数据集默认。
        base = (fmt if fmt is not None else self.dataset_format) \
            or "You are a careful problem solver."
        parts = [base]
        if self.strategy.text:
            parts.append(self.strategy.text)
        if few_shot:
            parts.append("Relevant past experiences:\n" + few_shot)
        return "\n\n".join(parts)

    # ---- 答案抽取 + 判分 ----
    #
    # 26.12.1 判分审计（26.12.1-reps/report_grading_audit.md §3/§5/§8）后的
    # 抽取规则。与旧版的差别：
    #   - 规则 3 的空白匹配不跨行（"Final answer:" 标题行不再把下一行的
    #     "Answer: 3450" 整行捕获进来）；
    #   - 标题行（"### Final Answer:" 等，冒号后无内容）取下一个非空行；
    #   - 占位符回显同时认 <integer> / <final answer> / <answer> /
    #     <number> / <short answer>（格式指令实际写的是 "### <integer>"）；
    #   - 规则 6 兜底加截断守卫：没有任何终答标记、末行不像独立答案行
    #     （截断的思考）时不再取"全文最后一个数字"。
    #
    # 标题行识别：整行只有标记词 + 冒号（可带 markdown 装饰），冒号后无值。
    _ANSWER_HEADING = re.compile(
        r"^\s*[#>*\s]*"
        r"(?:the\s+)?(?:final\s+answer|answer|最终答案|答案)"
        r"[\s*]*[:：][*\s]*$",
        re.IGNORECASE,
    )
    # 思考口吻的续句开头（截断守卫用）：这些词起头的末行不是终答
    _THINKING_RESUME = re.compile(
        r"^\s*(?:but|wait|however|actually|hmm|hold on|let me|so\b|now\b|"
        r"alternatively|maybe|perhaps|check|verify|recheck|on second thought)",
        re.IGNORECASE,
    )

    @staticmethod
    def _rule3_candidates(raw: str, clean) -> list[tuple[int, str]]:
        """规则 3：Answer: / answer is / 最终答案 标记。

        每行独立匹配、不跨行（审计 §3.1：旧版 "Final answer:" 标题行的
        \\s* 跨过换行，把下一行 "Answer: 3450" 整行捕获进来）。同一行里
        "Answer:" 优先于 "final answer" 标题（标题在前、真标记在后）。
        冒号后无值的标题行 → 取下一个非空行。返回 (行首偏移, 值) 列表，
        由调用方取最后一个。
        """
        import re
        marker = re.compile(
            r"(?:answer[ \t]*[:：]|the answer is|answer is|最终答案|答案(?:是为|是|:))"
            r"[ \t]*[:：]?[ \t]*([^\n]*)",
            re.IGNORECASE,
        )
        heading = re.compile(
            r"(?:final answer|the answer is|answer is|answer|最终答案|答案)"
            r"[ \t]*[:：][ \t]*$",
            re.IGNORECASE,
        )
        # 截断守卫：数字后句号还续着句子（"3450. But wait, maybe I
        # should" / "82? But I need to check"）→ 被截断的思考，不是终答，
        # 整条捕获丢弃。句号收尾（后面没内容）正常收。
        def _truncated(val: str) -> bool:
            return bool(re.search(r"\d[.。?？]\s+\S", val))

        out: list[tuple[int, str]] = []
        offset = 0
        lines = raw.split("\n")
        for i, line in enumerate(lines):
            m = None
            for m in marker.finditer(line):
                pass
            if m and m.group(1).strip():
                val = clean(m.group(1).strip())
                if val and not _truncated(val):
                    out.append((offset + m.start(), val))
            elif heading.search(line.strip().strip("#>* ")):
                # 标题行：冒号后无值，真答案在后面的非空行
                for follow in lines[i + 1:]:
                    ls = follow.strip()
                    if not ls or TaskLM._ANSWER_HEADING.match(ls):
                        continue
                    if ls.startswith("#") and not re.match(r"#{3,4}\s*-?\d", ls):
                        continue
                    val = clean(ls)
                    if val and not _truncated(val):
                        out.append((offset, val))
                    break
            offset += len(line) + 1
        return out

    @staticmethod
    def extract_answer(raw: str) -> str:
        """从 LLM 原始输出抽取最终答案。

        终答标记几乎总在 CoT 末尾，而解题过程中充满行内数学（$1$ through
        $20$）与复述数字——因此所有标记规则均取【最后一次】匹配，且多类
        标记之间按"谁更靠近文末谁赢"（last-marker-wins），避免抓到 CoT
        中段的数字：

          0. 占位符回显：'### <integer>' 等被原样照抄，真答案在下一行
          1. \\boxed{...}        —— LaTeX 标准答案包装
          2. ### <数字>          —— GEPA/AIME 终答标记（#### N 亦兼容）
          3. "Answer: X" / "The answer is X" / "最终答案: X"（不跨行）
             标题行（冒号后无值）取下一个非空行
          4. <answer>X</answer> 标签
          5. $X$ / \\$X$ / **X** 行内包装里的数字
          6. 末行像独立答案行时取该行的数字（兜底；截断思考不走）
        规则 0-5 按出现位置竞争；都找不到则走 6；再找不到返回去掉首尾
        空白的原文。
        """
        import re
        candidates: list[tuple[int, str]] = []   # (标记起始位置, 抽取值)

        def _clean_capture(val: str) -> str:
            # 剥 markdown 引用/加粗装饰（"> 4"）；纯标点捕获拒收
            val = val.lstrip(">#* \t").strip()
            # 捕获值以句号收尾且句号前是数字 → 去掉句号（"42." → "42"，
            # 与旧版 [^\n] 捕获的 [.。]?\s*$ 行为一致）。句子中间的
            # 句号不动（"John has 3450 animals." 的句号在词后）。
            val = re.sub(r'(?<=\d)[.。]\s*$', '', val)
            return val if val and re.search(r"[0-9A-Za-z]", val) else ""

        # 0) 占位符回显：格式指令里的 '### <integer>' / '<final answer>' /
        #    '<answer>' / '<number>' / '<short answer>' 被当标题原样照抄、
        #    真答案在其后（同行，或下一非空行——跳过 markdown 标题行）。
        m = None
        for m in re.finditer(
                r"#{1,4}\s*<(?:final answer|integer|answer|number|short answer)>",
                raw, re.IGNORECASE):
            pass
        if m:
            rest = raw[m.end():]
            same_line = rest.split("\n", 1)[0].strip()
            if same_line:
                val = same_line
            else:
                val = ""
                for line in rest.split("\n")[1:]:
                    ls = line.strip()
                    if ls and not ls.startswith("#"):
                        val = ls
                        break
            val = _clean_capture(val)
            if val:
                candidates.append((m.end(), val))

        # 1) \boxed{...}（取最后一个；花括号配对，支持嵌套）
        last = raw.rfind("\\boxed")
        if last != -1:
            start = raw.find("{", last)
            if start != -1:
                depth = 0
                closed = False
                for i in range(start, len(raw)):
                    if raw[i] == "{":
                        depth += 1
                    elif raw[i] == "}":
                        depth -= 1
                        if depth == 0:
                            candidates.append((last, raw[start + 1:i].strip()))
                            closed = True
                            break
                if not closed:
                    candidates.append((last, raw[start + 1:].strip()))

        # 2) ### <终答> 标记（GEPA/AIME 格式；取最后一个）。
        #    # 后是数字 → 取该数字；# 后是算式（"### 1 + 11 + 37 = 49"，
        #    审计 §5.2）→ 取整行交给比较层的等式右值。markdown 标题
        #    "### Solution" 不会误中（要求数字或含 = 的算式开头）。
        m = None
        for m in re.finditer(r"#{3,4}\s*(-?\d[\d,]*(?:\.\d+)?)", raw):
            pass
        m2 = None
        for m2 in re.finditer(r"#{3,4}\s*(-?\d[^\n]*=[^\n]+)", raw):
            pass
        # 同一个 ### 标记同时命中两条时算式优先（数字正则只取到算式
        # 的第一个数）；不同标记之间仍按位置 last-wins
        if m and (m2 is None or m.start() > m2.start()):
            candidates.append((m.start(), m.group(1)))
        if m2:
            candidates.append((m2.start(), m2.group(1).strip()))

        # 3) "Answer: X" / "The answer is X" / "最终答案: X"：逐行、
        #    不跨行、同行 Answer: 优先（见 _rule3_candidates），取最后一个。
        candidates.extend(TaskLM._rule3_candidates(raw, _clean_capture))

        # 4) <answer>X</answer> 标签（取最后一个）
        m = None
        for m in re.finditer(r"<answer>\s*(.+?)\s*</answer>", raw, re.IGNORECASE):
            pass
        if m and m.group(1).strip():
            candidates.append((m.start(), m.group(1).strip()))

        # 5) $X$ / \$X$ / **X** 行内包装的数字（取最后一个）。
        #    货币不算包装："**$3450**" 是句子里的加粗钱数，不是终答
        #    标记——跳过，让规则 3 的整句捕获赢（审计 §3.1）。
        m = None
        for mm in re.finditer(r"\$\\?([-\d,.]+)\$|\*\*(\$?[-\d,.]+)\*\*", raw):
            if mm.group(2) and mm.group(2).startswith("$"):
                continue
            m = mm
        if m:
            val = next(g for g in m.groups() if g)
            candidates.append((m.start(), val))

        # 规则 0-5 按位置竞争：越靠近文末越可能是终答
        if candidates:
            _, val = max(candidates, key=lambda c: c[0])
            if val:
                return val

        # 6) 兜底：只在【末行像独立答案行】时取该行唯一的数字。
        #    审计 §3.2/§5.2 的假阳性都来自旧版"全文最后一个数字"——
        #    截断的思考（"…the answer is 3450. But wait, maybe I should"）
        #    里撞上的数被当成终答。现在没有任何终答标记时：
        #      - 末行就是一个数（可带 $ % 句号）→ 取它；
        #      - 末行是 ≤8 个词的短句且恰含一个数字、不以思考口吻续句
        #        → 取那个数字；
        #      - 其余（长段思考、多数字、续句）→ 返回原文，judger 判错。
        from .grading import _NUM_RE
        lines = [ln.strip() for ln in raw.strip().split("\n") if ln.strip()]
        last_line = lines[-1] if lines else ""
        if re.fullmatch(r"[-$]?[\d,]+(?:\.\d+)?(?:/\d+)?[$%.]?", last_line):
            return last_line.strip("$%.")
        if (len(last_line.split()) <= 8
                and not TaskLM._THINKING_RESUME.match(last_line)
                and not re.search(r"\d[.。?？]\s+\S", last_line)
                and not re.search(r"(?:,|and|or|but|so|because|since|which|the|a|an|of|to|is|are)\s*$",
                                  last_line, re.IGNORECASE)):
            nums = _NUM_RE.findall(last_line)
            if len(nums) == 1:
                return nums[0].replace(" ", "")
        return raw.strip()

    @staticmethod
    def normalize_answer(ans: str, answer_type: str) -> str | float | None:
        """归一化答案。numeric 返回 float，exact 返回 str，失败 None。"""
        import re
        s = (ans or "").strip()
        # 先剥 \boxed{...} 取其内容（再处理残留的裸 \ 与 {}）
        m = re.search(r"\\boxed\{(.+?)\}", s)
        if m:
            s = m.group(1)
        s = re.sub(r"[\\{}]", "", s)      # 去残留反斜杠 / 花括号
        s = s.replace(" ", "")
        if answer_type == "numeric":
            try:
                if "/" in s:             # 分数 a/b
                    a, b = s.split("/")
                    return float(a) / float(b)
                return float(s)
            except (ValueError, ZeroDivisionError):
                return None
        return s.lower()                  # exact：小写化字符串

    @classmethod
    def is_correct(cls, predicted: str, gold: str, answer_type: str) -> bool:
        """内置简单判分（无 judger 时回退用）。

        predicted 可以是 \boxed{...} 形式（normalize 会剥离）。
        numeric 用「绝对 1e-6 或相对 1e-4」双容差，覆盖 2/3 vs 0.6667
        这类四舍五入。
        """
        if answer_type == "freeform":
            return False                 # freeform 必须靠 judger（SQuAD 等）
        p = cls.normalize_answer(predicted, answer_type)
        g = cls.normalize_answer(gold, answer_type)
        if p is None or g is None:
            return False
        if answer_type == "numeric":
            if p == g:
                return True
            denom = max(abs(g), 1e-12)
            return abs(p - g) < 1e-6 or abs(p - g) / denom < 1e-4
        return p == g                    # exact 字符串比对

    def _parse_output(self, raw: str, gold_answer: Optional[str],
                      answer_type: str,
                      judger: Optional[callable] = None) -> tuple[str, bool]:
        """抽取答案并据 gold_answer 判对错。无 gold_answer 时默认错。

        answer_type ∈ {verifiable, redaction} 时【不做答案抽取】：这类任务对
        模型的完整回答判分（逐约束校验 / PII 泄漏检查），抽取短答案会破坏
        约束验证。此时 answer 即完整 raw，直接交给 judger。

        judger: 按样本数据集选出的判分器（混合数据集）；None 时用
        self.judger（单数据集默认）。

        其余类型：抽取答案后，优先用 judger，否则回退内置 is_correct。
        judger 抛 ImportError 时向上冒泡（缺依赖须显式暴露，不能被当成"答错"
        静默吞掉）；其它异常保守判 False。
        """
        if judger is None:
            judger = self.judger
        # verifiable / redaction：判完整回答，不抽取
        if answer_type in ("verifiable", "redaction"):
            answer = (raw or "").strip()        # 存储/展示用（strip 后）
            if gold_answer is None:
                return answer, False
            if judger is not None:
                try:
                    # 判分传【未 strip】的完整 raw：官方 IFBench strict 语义下
                    # check_following 收到原始回答（no_whitespace / end_checker
                    # 等约束对首尾空白敏感）；judger 内部自行做空白门槛。
                    return answer, bool(judger(raw or "", gold_answer))
                except ImportError:
                    raise                       # 缺依赖/环境：显式暴露，勿判 False
                except Exception:
                    return answer, False
            # 无 judger 时无法验证结构化约束，判 False
            return answer, False

        answer = self.extract_answer(raw)
        if gold_answer is None:
            return answer, False
        if judger is not None:
            try:
                return answer, bool(judger(answer, gold_answer))
            except ImportError:
                raise
            except Exception as e:
                # 审计 §8：judger 抛异常不再静默判错——打日志留痕，
                # 判决仍保守为 False（不中断评测）
                print(f"[WARN] judger raised {type(e).__name__}: {e}; "
                      f"answer={answer[:60]!r} gold={str(gold_answer)[:60]!r} "
                      f"-> judged False")
                return answer, False
        return answer, self.is_correct(answer, gold_answer, answer_type)

    # ---- 打分（候选筛选用）----
    def score(self, trace: Trace) -> float:
        """对一次运行打分。占位：答对 1.0，否则按轨迹长度给微小分。"""
        if trace.result.correct:
            return 1.0
        return min(0.3, len(trace.trajectory) / 1000.0)

    # ---- 策略迭代 ----
    def update_strategy(self, new_strategy: Strategy) -> None:
        """用反思产出的长期策略更新当前策略。"""
        self.strategy = new_strategy

    def mutate(self, feedback: str, candidates: int = 1) -> list[Strategy]:
        """基于反馈生成 prompt 策略变体（用于迭代闭环）。

        有 key 时让 LLM 改写当前策略；无 key 时占位拼接。
        """
        c = self._get_client()
        out: list[Strategy] = []
        if c.is_real:
            for i in range(candidates):
                sys = ("You are a prompt optimizer. Rewrite the current strategy "
                       "based on the following feedback. Keep it concise and "
                       "reusable. Output only the rewritten strategy text.")
                usr = (f"Current strategy:\n{self.strategy.text}\n\n"
                       f"Feedback:\n{feedback}\n\nOutput rewrite variant #{i+1}.")
                new_text = self._call_llm(sys, usr)
                out.append(Strategy(
                    text=new_text, version=self.strategy.version + 1,
                    parent_version=self.strategy.version,
                ))
        else:
            for i in range(candidates):
                new_text = f"{self.strategy.text}\n# reflection note {i}: {feedback[:80]}"
                out.append(Strategy(
                    text=new_text, version=self.strategy.version + 1,
                    parent_version=self.strategy.version,
                ))
        return out


# ---------------------------------------------------------------------------
# ReflectionLM —— 反思模型
# ---------------------------------------------------------------------------


class ReflectionLM:
    """反思模型封装。

    reflect()  : 分析一批轨迹 → 产出 (短期规律, 长期策略)
    extract_pattern_from_question() : 阶段二"动态学习"用——
                 对单个未命中问题临时归纳一条短期规律。
    """

    def __init__(self, embedder: Optional[Embedder] = None,
                 pattern_gen_mode: Optional[str] = None,
                 reflect_wrong_only: Optional[bool] = None,
                 cross_aware_gen: Optional[bool] = None,
                 temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None,
                 thinking_budget: Optional[int] = None) -> None:
        cfg = get_config()
        self.model = cfg.reflection_model
        self.timeout = cfg.reflection_timeout
        # 思考预算（仅 vLLM 端点生效；0=不限制）。显式传入优先（CLI）
        self.thinking_budget = (cfg.reflection_thinking_budget
                                if thinking_budget is None
                                else int(thinking_budget))
        # 显式传入优先（CLI），否则读 .env/config
        self.temperature = (cfg.reflection_temperature if temperature is None
                            else float(temperature))
        self.max_tokens = (cfg.reflection_max_tokens if max_tokens is None
                           else int(max_tokens))
        self.enable_thinking = cfg.reflection_enable_thinking
        self.max_context_len = cfg.reflection_max_context_len
        self.extra_params = cfg.extra_params
        self.embedder = embedder or Embedder()
        # llm 精选模型：空则继承 REFLECTION_MODEL（和 timeout/temperature 等参数一起复用）
        self.judge_model = cfg.match_judge_model or self.model
        # 短期规律生成配置（pattern_gen_mode 显式传入优先，否则读 .env）
        self.pattern_gen_mode = (pattern_gen_mode or cfg.pattern_gen_mode).lower()
        self.pattern_max_traces = cfg.pattern_max_traces
        if self.pattern_gen_mode not in ("basic", "rich"):
            raise ValueError(
                f"unknown pattern_gen_mode {self.pattern_gen_mode!r}; "
                f"choose 'basic' or 'rich'")
        # STEVE 式错误驱动反思：true 时只从错误轨迹提取规律/反馈，
        # 过滤已正确样本的"噪声梯度"（STEVE, arXiv:2609.23716）
        # 显式传入优先，否则读 .env
        self.reflect_wrong_only = (cfg.reflect_wrong_only
                                   if reflect_wrong_only is None
                                   else bool(reflect_wrong_only))
        # 跨感知生成（cross-aware generation）：反思时互相注入对方当前状态——
        #   pattern 提示看当前长期策略（被告知"方法论归策略，你只写实例级规律"）
        #   strategy 提示看 KB 已有规律（被告知"实例级规律已由 KB 覆盖，你只写方法论"）
        # 目的：避免两类知识重复覆盖同一内容。显式传入优先，否则读 .env
        self.cross_aware_gen = (cfg.cross_aware_gen
                                if cross_aware_gen is None
                                else bool(cross_aware_gen))

    def _call_llm(self, system: str, user: str,
                  model: Optional[str] = None) -> str:
        """真实模型调用。无 key 时回退占位。

        model: 可选模型名覆盖（默认 self.model）。
        """
        return _get_reflection_client().chat(
            model or self.model, system, user, timeout=self.timeout,
            temperature=self.temperature, max_tokens=self.max_tokens,
            enable_thinking=self.enable_thinking,
            max_context_len=self.max_context_len,
            extra_params=self.extra_params,
            thinking_budget=self.thinking_budget,
        )

    # ---- GEPA 辅助：静态工具方法 ----
    @staticmethod
    def _count_reasoning_steps(reasoning: str) -> int:
        """Roughly count reasoning steps (by sentence / newline / markers)."""
        if not reasoning:
            return 0
        import re
        segments = re.split(
            r'[.\n]|(?:Step\s*\d+)|(?:First|Second|Next|Finally|Therefore)',
            reasoning, flags=re.IGNORECASE)
        return max(1, len([s for s in segments if s.strip()]))

    @staticmethod
    def _classify_error_type(prediction: str, ground_truth: str,
                             reasoning: str) -> str:
        """Generic error classification (dataset-agnostic).

        v3's version is AIME-specific (checks 0-999 integer range); here we
        degrade to a simple two-way split for non-AIME datasets, avoiding
        hardcoded AIME assumptions in the general flow.
        """
        if not prediction or not prediction.strip():
            return "no_answer_extracted"
        return "wrong_answer"

    # ---- GEPA 辅助：诊断反馈与错误聚类 ----
    def _reflection_window(self) -> int:
        """反思 prompt 的上下文窗口（token）。

        取 REFLECTION_MAX_CONTEXT_LEN（HTTP 路径用同一个键注入 max_model_len），
        否则 SRO_VLLM_MAX_MODEL_LEN，否则保守默认 32768。
        """
        cfg = get_config()
        return (self.max_context_len or cfg.sro_vllm_max_model_len
                or _DEFAULT_CONTEXT_TOKENS)

    def _token_counter(self):
        """反思客户端提供的真实 token 计数函数；提供不了时返回 None（退回粗估）。

        真机 2026-12-10/11 两次溢出都出在粗估上：轨迹截到估计 ~1.6 千 token
        仍然放不下，说明固定部分的 real token 远多于估计。有 tokenizer 就用
        tokenizer 数，预算才可靠。
        """
        try:
            client = _get_reflection_client()
        except Exception:
            return None
        fn = getattr(client, "token_count", None)
        return fn if callable(fn) else None

    def _trace_budget(self, n_traces: int, fixed_text: str, count=None) -> int:
        """每条轨迹可用的 token 预算 =（窗口 − 输出上限 − 余量 − 固定文字）/ 轨迹数。

        预算小到放不下有意义的一段时抬到 256 并告警——那说明父策略本身
        快占满窗口，应调小 MAX_PROMPT_LENGTH 或 REFLECTION_MAX_TOKENS。
        """
        counter = count or _approx_tokens
        window = self._reflection_window()
        fixed = counter(fixed_text)
        per = (window - self.max_tokens - _REFLECTION_OUTPUT_RESERVE - fixed) \
            // max(1, n_traces)
        if per < 256:
            print(f"[WARN] reflection context budget is nearly exhausted: window "
                  f"{window} tokens, output reserve {self.max_tokens}, fixed text "
                  f"~{fixed} tokens, {n_traces} traces -> {per} tokens per trace; "
                  f"using 256 (the prompt may still overflow). Lower "
                  f"MAX_PROMPT_LENGTH or REFLECTION_MAX_TOKENS.")
            per = 256
        return per

    def _build_diagnostic_feedback(self, traces: list[Trace],
                                   fixed_text: Optional[str] = None,
                                   scale: float = 1.0,
                                   per_trace: Optional[int] = None,
                                   count=None) -> str:
        """Build diagnostic feedback text from minibatch traces.

        Adapts v3's _build_diagnostic_feedback to SRO's Trace objects.
        reflect_wrong_only=True 时只保留错误轨迹（STEVE 式错误驱动，
        已正确样本的反馈是噪声梯度）。

        fixed_text：这条反思 prompt 里不改动的部分（父策略等）。给了就按
        上下文窗口给每条轨迹分预算并截断；None 不截断（旧行为）。
        count：真实 token 计数函数；None 用粗估。
        """
        if self.reflect_wrong_only:
            traces = [t for t in traces if not t.result.correct]
        lines = []
        counter = count or _approx_tokens
        if per_trace is None and fixed_text is not None:
            per_trace = self._trace_budget(len(traces), fixed_text, count)
        if per_trace is not None:
            # scale < 1：溢出重试时同比缩小；128 是仍保留头尾两段的下限
            per_trace = max(128, int(per_trace * scale))
        raw = kept = 0
        for i, t in enumerate(traces):
            status = "CORRECT" if t.result.correct else "WRONG"
            error_type = "" if t.result.correct else self._classify_error_type(
                t.result.answer, "", t.trajectory)
            trajectory = t.trajectory
            raw += counter(trajectory)
            head = (
                f"--- Example {i+1} [{status}]"
                f"{f'  Error type: {error_type}' if error_type else ''}\n"
                f"Problem: {t.query or t.problem}\n"
                f"Model's full reasoning:\n"
            )
            tail = (
                f"\nModel's answer: {_answer_field(t)}\n"
                f"Correct answer: {t.context.get('gold_answer', 'N/A')}\n"
            )
            if not t.result.correct:
                tail += (
                    f"Diagnosis: The model produced {error_type.replace('_', ' ')}. "
                    f"Reasoning length: {self._count_reasoning_steps(t.trajectory)} estimated steps. "
                    f"Got '{_answer_field(t)}'.\n"
                )
            if per_trace is not None:
                # 这条记录的预算 = 每条额度 − 除轨迹以外的全部文字
                trajectory = _cut_to_tokens(
                    trajectory,
                    per_trace - counter(head) - counter(tail) - 4, count)
                kept += counter(trajectory)
            lines.append(head + trajectory + tail)
        if per_trace is not None and kept < raw:
            print(f"[Reflection] trajectories truncated to fit the context window: "
                  f"~{raw} -> ~{kept} tokens over {len(traces)} traces "
                  f"(window {self._reflection_window()}, output reserve {self.max_tokens}, "
                  f"counted {'by the tokenizer' if count is not None else 'by estimate'})")
        return "\n".join(lines)

    def _cluster_error_patterns(self, traces: list[Trace]) -> str:
        """Cross-sample error pattern clustering summary."""
        errors = [t for t in traces if not t.result.correct]
        if not errors:
            return "No errors in this batch."

        error_types = {}
        for t in errors:
            et = self._classify_error_type(t.result.answer, "", t.trajectory)
            error_types[et] = error_types.get(et, 0) + 1

        summary_lines = [f"Error pattern summary ({len(errors)} wrong out of {len(traces)}):"]
        for et, count in sorted(error_types.items(), key=lambda x: -x[1]):
            summary_lines.append(f"  - {et.replace('_', ' ')}: {count} case(s)")
        return "\n".join(summary_lines)

    # ---- 阶段一：批量反思 ----
    def reflect(self, traces: list[Trace],
                strategy_text: Optional[str] = None,
                kb_patterns: Optional[list[str]] = None,
                ) -> tuple[list[Example], Strategy]:
        """分析一批轨迹，产出短期规律 + 长期策略。按 pattern_gen_mode 分发。

        basic: 每批最多 6 条（wrong[:3]+correct[:3] 各 1 角度），轨迹截 200 字符。
        rich:  每批最多 ~35 条（wrong/correct 各至多 pattern_max_traces 条 × 2 角度
               + 错误聚类至多 3 条），轨迹截 2000 字符。

        cross_aware_gen=True 时调用方应传入 strategy_text（当前长期策略）
        与 kb_patterns（KB 已有规律文本），反思提示据此互斥分工、避免重复。

        返回:
            short_patterns: 特定例子/短期规律（带 embedding）
            long_strategy:  长期策略（System Prompt 级方法论）
        """
        if self.pattern_gen_mode == "rich":
            return self._reflect_rich(traces, strategy_text, kb_patterns)
        return self._reflect_basic(traces, strategy_text, kb_patterns)

    # ---- cross_aware_gen 辅助：互斥分工提示片段 ----
    def _pattern_awareness_note(self, strategy_text: Optional[str]) -> str:
        """pattern 提示的注入片段：展示当前策略，约束 pattern 只写实例级内容。"""
        if not self.cross_aware_gen:
            return ""
        strategy_text = (strategy_text or "").strip() or "(empty - no strategy yet)"
        return (
            f"\n\n[Context - current long-term strategy the solver already follows]\n"
            f"{strategy_text}\n"
            f"[Constraint] The strategy above already covers methodology-level "
            f"advice. Do NOT restate it. Write ONLY instance-level lessons: "
            f"concrete pitfalls or practices tied to THIS problem's specifics "
            f"(numbers, structure, trick). If your lesson could be moved into "
            f"the strategy without losing information, it is too general - "
            f"discard it and extract a more specific one."
        )

    def _strategy_awareness_note(self, kb_patterns: Optional[list[str]]) -> str:
        """strategy 提示的注入片段：展示 KB 已有规律，约束策略只写方法论。"""
        if not self.cross_aware_gen:
            return ""
        if kb_patterns:
            listing = "\n".join(f"- {p[:120]}" for p in kb_patterns[:15])
            covered = (f"The knowledge base already stores these instance-level "
                       f"lessons:\n{listing}")
        else:
            covered = ("The knowledge base currently stores no instance-level "
                       "lessons.")
        return (
            f"\n\n[Context - {covered}]\n"
            f"[Constraint] Instance-level lessons are already covered by the "
            f"knowledge base above and will be injected per-problem at solve "
            f"time. Do NOT restate them. Summarize ONLY methodology-level "
            f"strategy: general reasoning principles, planning and verification "
            f"habits that apply across problems, independent of any specific "
            f"problem's features."
        )

    def _reflect_basic(self, traces: list[Trace],
                       strategy_text: Optional[str] = None,
                       kb_patterns: Optional[list[str]] = None,
                       ) -> tuple[list[Example], Strategy]:
        """basic 模式：原有逻辑，每批最多 6 条规律。"""
        correct = [t for t in traces if t.result.correct]
        wrong = [t for t in traces if not t.result.correct]
        if self.reflect_wrong_only:
            correct = []   # 错误驱动：不从正确轨迹提取规律
        c = _get_reflection_client()

        patterns: list[Example] = []
        pattern_note = self._pattern_awareness_note(strategy_text)
        strategy_note = self._strategy_awareness_note(kb_patterns)
        if c.is_real:
            # 短期规律：让 LLM 从错题/对题中提炼要点
            for t in wrong[:3]:
                sys = "You are an experience distillation assistant. Extract one reusable pitfall-avoidance lesson from this failed trajectory (one sentence)."
                usr = f"Problem:\n{t.query or t.problem}\nWrong answer:\n{_answer_field(t)}\nTrajectory excerpt:\n{t.trajectory[:200]}{pattern_note}"
                text = self._call_llm(sys, usr)
                p = Example(text=text, source_run_id=t.run_id, polarity=-1)
                p.embedding = self.embedder.embed(text)
                patterns.append(p)
            for t in correct[:3]:
                sys = "You are an experience distillation assistant. Extract one reusable effective practice from this correct trajectory (one sentence)."
                usr = f"Problem:\n{t.query or t.problem}\nTrajectory excerpt:\n{t.trajectory[:200]}{pattern_note}"
                text = self._call_llm(sys, usr)
                p = Example(text=text, source_run_id=t.run_id, polarity=+1)
                p.embedding = self.embedder.embed(text)
                patterns.append(p)
            # 长期策略
            sys = "You are a meta-learning methodology expert. Summarize a general problem-solving strategy."
            usr = f"Summarize the common lessons from these {len(traces)} trajectories.{strategy_note}"
            long_text = self._call_llm(sys, usr)
        else:
            # 占位逻辑（无 key）
            for t in wrong[:3]:
                p = Example(
                    text=f"Common mistake on problems like '{(t.query or t.problem)[:20]}': {t.result.answer[:30]}",
                    source_run_id=t.run_id, polarity=-1,
                )
                p.embedding = self.embedder.embed(p.text)
                patterns.append(p)
            for t in correct[:3]:
                p = Example(
                    text=f"Effective practice: {t.trajectory[:60]}",
                    source_run_id=t.run_id, polarity=+1,
                )
                p.embedding = self.embedder.embed(p.text)
                patterns.append(p)
            long_text = self._call_llm(
                system="You are a meta-learning methodology expert. Summarize a general problem-solving strategy.",
                user=f"Summarize the common lessons from these {len(traces)} trajectories.",
            )

        long_strategy = Strategy(text=long_text, version=1)
        return patterns, long_strategy

    def _reflect_rich(self, traces: list[Trace],
                      strategy_text: Optional[str] = None,
                      kb_patterns: Optional[list[str]] = None,
                      ) -> tuple[list[Example], Strategy]:
        """rich 模式：多角度提取 + 错误聚类，产量约为 basic 的 6 倍。

        每条 wrong trace 产 2 条规律：
            a) 错误步骤定位（第一步错在哪 + 纠正规则），polarity=-1
            b) 避坑教训（与 basic 同角度），polarity=-1
        每条 correct trace 产 2 条规律：
            a) 有效做法（与 basic 同角度），polarity=+1
            b) 触发规则（"当题目出现特征 X 时，用技巧 Y"——以题目特征为键，
               向量检索命中率更高），polarity=+1
        batch 级：错误聚类规律至多 3 条，polarity=-1。
        轨迹截断放宽到 2000 字符（basic 是 200）。
        """
        correct = [t for t in traces if t.result.correct]
        wrong = [t for t in traces if not t.result.correct]
        if self.reflect_wrong_only:
            correct = []   # 错误驱动：不从正确轨迹提取规律
        cap = max(1, self.pattern_max_traces)
        c = _get_reflection_client()

        patterns: list[Example] = []
        pattern_note = self._pattern_awareness_note(strategy_text)
        strategy_note = self._strategy_awareness_note(kb_patterns)

        def _add(text: str, run_id: str, polarity: int) -> None:
            text = (text or "").strip()
            if not text:
                return
            p = Example(text=text, source_run_id=run_id, polarity=polarity)
            p.embedding = self.embedder.embed(text)
            patterns.append(p)

        if c.is_real:
            # ---- a) wrong traces × 2 角度 ----
            for t in wrong[:cap]:
                gold = t.context.get("gold_answer", "N/A")
                # 角度1：错误步骤定位
                sys1 = ("You are an experience distillation assistant. Compare the model's "
                        "reasoning with the correct answer, locate the FIRST erroneous step, "
                        "and state a correction rule that prevents this error class "
                        "(one or two sentences).")
                usr1 = (f"Problem:\n{t.query or t.problem}\n"
                        f"Model's answer: {_answer_field(t)}\n"
                        f"Correct answer: {gold}\n"
                        f"Full reasoning:\n{t.trajectory[:2000]}{pattern_note}")
                _add(self._call_llm(sys1, usr1), t.run_id, -1)
                # 角度2：避坑教训（与 basic 同角度，但轨迹更长）
                sys2 = ("You are an experience distillation assistant. Extract one reusable "
                        "pitfall-avoidance lesson from this failed trajectory (one sentence).")
                usr2 = (f"Problem:\n{t.query or t.problem}\nWrong answer:\n{_answer_field(t)}\n"
                        f"Trajectory excerpt:\n{t.trajectory[:2000]}{pattern_note}")
                _add(self._call_llm(sys2, usr2), t.run_id, -1)

            # ---- b) correct traces × 2 角度 ----
            for t in correct[:cap]:
                # 角度1：有效做法
                sys3 = ("You are an experience distillation assistant. Extract one reusable "
                        "effective practice from this correct trajectory (one sentence).")
                usr3 = (f"Problem:\n{t.query or t.problem}\n"
                        f"Trajectory excerpt:\n{t.trajectory[:2000]}{pattern_note}")
                _add(self._call_llm(sys3, usr3), t.run_id, +1)
                # 角度2：触发规则（题目特征 → 技巧）
                sys4 = ("You are an experience distillation assistant. From this correct "
                        "trajectory, extract one TRIGGER RULE in the form: "
                        "'When a problem has feature X, use technique Y.' "
                        "Keep it to one sentence and make the feature X concrete "
                        "(problem-type keywords, given conditions, or structure).")
                usr4 = (f"Problem:\n{t.query or t.problem}\n"
                        f"Trajectory excerpt:\n{t.trajectory[:2000]}{pattern_note}")
                _add(self._call_llm(sys4, usr4), t.run_id, +1)

            # ---- c) batch 级错误聚类（至多 3 条）----
            if len(wrong) >= 2:
                digest_lines = []
                for i, t in enumerate(wrong[:cap], 1):
                    gold = t.context.get("gold_answer", "N/A")
                    digest_lines.append(
                        f"[{i}] Problem: {(t.query or t.problem)[:150]}\n"
                        f"    Model answer: {_answer_field(t)} | Correct: {gold}")
                digest = "\n".join(digest_lines)
                sys5 = ("You are an error-pattern analyst. Cluster the following failed "
                        "problems by their shared root cause, and for each cluster with "
                        "2+ problems output one reusable lesson starting with "
                        "'Problems involving ...'. Output at most 3 lessons, "
                        "one per line, no numbering.")
                cluster_text = self._call_llm(sys5, digest + pattern_note)
                for line in (cluster_text or "").split("\n"):
                    line = line.strip(" -*\t")
                    if len(line) >= 20:  # 过滤空行/碎行
                        _add(line, "", -1)
                        if sum(1 for p in patterns if p.source_run_id == "") >= 3:
                            break

            # ---- 长期策略（与 basic 相同）----
            sys6 = "You are a meta-learning methodology expert. Summarize a general problem-solving strategy."
            usr6 = f"Summarize the common lessons from these {len(traces)} trajectories.{strategy_note}"
            long_text = self._call_llm(sys6, usr6)
        else:
            # 占位逻辑（无 key）：模拟 rich 的产量结构
            for t in wrong[:cap]:
                _add(f"Error localization on '{(t.query or t.problem)[:30]}': "
                     f"got {t.result.answer[:20]}", t.run_id, -1)
                _add(f"Common mistake on problems like '{(t.query or t.problem)[:20]}': "
                     f"{t.result.answer[:30]}", t.run_id, -1)
            for t in correct[:cap]:
                _add(f"Effective practice: {t.trajectory[:60]}", t.run_id, +1)
                _add(f"When a problem resembles '{(t.query or t.problem)[:30]}', "
                     f"apply the approach used here", t.run_id, +1)
            if len(wrong) >= 2:
                _add(f"Problems involving this batch share failure mode "
                     f"({len(wrong)} cases)", "", -1)
            long_text = self._call_llm(
                system="You are a meta-learning methodology expert. Summarize a general problem-solving strategy.",
                user=f"Summarize the common lessons from these {len(traces)} trajectories.",
            )

        long_strategy = Strategy(text=long_text, version=1)
        return patterns, long_strategy

    # ---- 测试时匹配：LLM 判断规律适用性 ----
    def judge_pattern_matches(self, question: str,
                              candidates: list[Example]) -> Optional[list[int]]:
        """让 LLM 判断候选规律中哪些真正适用于该问题（retrieve-then-rerank 的 rerank 步）。

        返回适用规律的下标列表（可为空 = 全不适用）；调用失败或输出解析失败
        返回 None（调用方应回落到纯 vector 匹配）。占位模式（无 key）直接返回 None。
        """
        if not candidates:
            return []
        c = _get_reflection_client()
        if not c.is_real:
            return None  # 占位模式无法做 LLM 判断，让调用方回落 vector

        lines = []
        for i, e in enumerate(candidates):
            tag = "DO" if e.polarity > 0 else "DON'T"
            lines.append(f"[{i}] ({tag}) {e.text}")
        listing = "\n".join(lines)
        sys = (
            "You are a strict retrieval judge. Given a problem and a list of "
            "numbered candidate lessons/rules, decide which candidates are "
            "genuinely APPLICABLE to solving this problem.\n\n"
            "Rules:\n"
            "1. A lesson is applicable ONLY IF its stated trigger condition or "
            "problem type demonstrably holds for THIS problem. Surface-level "
            "topic or wording similarity is NOT enough.\n"
            "2. Asymmetric cost: wrongly including a misleading lesson is much "
            "worse than wrongly excluding a helpful one. When in doubt, EXCLUDE. "
            "Returning [] is a normal and often correct answer.\n"
            "3. For DON'T lessons, ask instead: is this problem at concrete risk "
            "of that specific failure mode? If the failure mode is irrelevant to "
            "this problem, exclude it — an irrelevant warning is pure "
            "distraction.\n"
            "4. Judge each candidate independently; do not feel obliged to "
            "select any.\n\n"
            "Respond with ONLY a JSON array of applicable indices, e.g. [0,2], "
            "or []. No other text.")
        usr = f"Problem:\n{question}\n\nCandidates:\n{listing}"
        try:
            raw = self._call_llm(sys, usr, model=self.judge_model)
        except Exception:
            return None
        return self._parse_index_array(raw, len(candidates))

    @staticmethod
    def _parse_index_array(raw: str, n_candidates: int) -> Optional[list[int]]:
        """从 LLM 输出解析下标 JSON 数组。解析失败返回 None。"""
        import re
        if not raw:
            return None
        # 优先找 JSON 数组（容忍 markdown 代码块包裹）
        m = re.search(r"\[[\d\s,]*\]", raw)
        if not m:
            return None
        try:
            import json as _json
            arr = _json.loads(m.group(0))
        except Exception:
            return None
        if not isinstance(arr, list):
            return None
        # 过滤非法下标，保序去重
        seen: set[int] = set()
        out: list[int] = []
        for x in arr:
            if isinstance(x, bool):
                continue
            if isinstance(x, int) and 0 <= x < n_candidates and x not in seen:
                seen.add(x)
                out.append(x)
        return out

    # ---- GEPA 反思：生成新策略 ----
    def reflect_gepa(self, parent: Strategy, minibatch_traces: list[Trace],
                     iteration: int,
                     kb_patterns: Optional[list[str]] = None) -> str:
        """GEPA-style reflection: diagnostic feedback + error clustering -> new strategy text.

        Returns new prompt text (complete replacement). Caller cleans markdown
        fences and validates length. Uses v3's build_reflection_prompt structure
        but generalizes 'AIME' to 'the task' for multi-dataset support.

        cross_aware_gen=True 时调用方应传入 kb_patterns（KB 已有规律文本），
        新策略提示据此避免与 KB 规律重复（方法论/实例级分工）。
        """
        error_summary = self._cluster_error_patterns(minibatch_traces)
        sys = ("You are an expert prompt engineer. Return ONLY the new instruction text.")
        return self._call_with_context_retry(
            sys, lambda scale, keep: self._render_gepa_reflection(
                parent, minibatch_traces, error_summary, kb_patterns, scale, keep),
            label=f"GEPA reflection (iteration {iteration})")

    def _render_gepa_reflection(self, parent: Strategy, traces: list[Trace],
                                error_summary: str,
                                kb_patterns: Optional[list[str]],
                                scale: float, keep: Optional[int]):
        """渲染 GEPA 反思 prompt，返回 (prompt, 组成部分)。

        scale < 1 时每条轨迹的预算同比缩小；keep 是保留的轨迹条数。两者都
        只在溢出重试时使用。
        """
        if keep is not None:
            traces = traces[:keep]
        detailed_traces = self._build_diagnostic_feedback(
            traces, fixed_text=parent.text + error_summary, scale=scale,
            count=self._token_counter())
        reflection_prompt = (
            f"I provided an assistant with the following instruction to solve the task:\n\n"
            f"```\n{parent.text}\n```\n\n"
            f"The following are examples of different task inputs provided to the assistant\n"
            f"along with the assistant's response for each of them, and some feedback on\n"
            f"how the assistant's response could be better:\n\n"
            f"```\n{detailed_traces}\n```\n\n"
            f"---\n"
            f"Error pattern summary across the batch:\n"
            f"{error_summary}\n"
            f"---\n\n"
            f"Your task is to write a new instruction for the assistant.\n\n"
            f"Analyze the execution traces and feedback above:\n"
            f"1. Identify the root causes of failures — are they reasoning gaps, format issues,\n"
            f"   or missing verification steps?\n"
            f"2. Note any successful strategies the assistant used on correct examples.\n"
            f"3. Include any generalizable problem-solving heuristics that the current\n"
            f"   instruction omits.\n"
            f"4. Propose strategies the assistant can apply to unseen problems.\n\n"
            f"Provide the new instruction within ``` blocks.\n"
            f"The new instruction must be a complete replacement (not a diff or patch).\n"
            f"Do NOT include explanations — only the new instruction."
            f"{self._strategy_awareness_note(kb_patterns)}"
        )
        return reflection_prompt, {"parent strategy": parent.text,
                                   "traces": detailed_traces}

    def _log_prompt_breakdown(self, label: str, user: str, parts: dict, counter) -> None:
        """放不下时打印各部分的真实 token 数和原因，方便在服务器日志里直接定位。"""
        real = counter is not None
        counter = counter or _approx_tokens
        total = counter(user)
        window = self._reflection_window()
        detail = ", ".join(f"{name} ~{counter(text)}" for name, text in parts.items())
        print(f"[Reflection] {label} does not fit the context window: whole prompt "
              f"~{total} tokens counted {'by the tokenizer' if real else 'by estimate'} "
              f"(window {window}, output reserve {self.max_tokens}); {detail}")
        fixed = parts.get("parent strategy", parts.get("prompt versions"))
        if fixed is not None and counter(fixed) + self.max_tokens > window:
            print(f"[Reflection] the parent strategy alone (~{counter(fixed)} tokens) plus "
                  f"the output reserve ({self.max_tokens}) already exceeds the window: "
                  f"shorten INITIAL_PROMPT / MAX_PROMPT_LENGTH, lower "
                  f"REFLECTION_MAX_TOKENS, or use a reflection model with a larger window.")

    def _call_with_context_retry(self, system: str, render, label: str) -> str:
        """渲染反思 prompt 并调用；放不下上下文窗口时逐步缩小再试。

        render(scale, keep) 返回 (prompt, 组成部分)。顺序：轨迹预算减半
        4 档 → 只保留一半轨迹 → 四分之一。有真实 token 计数时发请求前
        先量一遍；没有计数就只能靠捕获溢出异常。到头还放不下时打印各部分
        的 token 数并说明原因（父策略本身放不下时重试是救不了的）。
        """
        counter = self._token_counter()
        window = self._reflection_window()
        plan = ((1.0, None), (0.5, None), (0.25, None), (0.125, None),
                (0.125, 2), (0.125, 4))
        last_error = None
        for attempt, (scale, keep) in enumerate(plan):
            user, parts = render(scale, keep)
            if counter is not None and counter(user) + self.max_tokens > window:
                fits = False
            else:
                try:
                    return self._call_llm(system=system, user=user)
                except Exception as e:
                    if not _is_context_overflow(e):
                        raise
                    last_error = e
                    fits = False
            if attempt == len(plan) - 1:
                break
            how = "fewer traces" if keep else "half the trajectory budget"
            print(f"[Reflection] {label}: prompt does not fit the context window"
                  f"{'' if last_error is None else ' (' + str(last_error)[:110] + ')'}; "
                  f"retrying with {how}")
        self._log_prompt_breakdown(label, user, parts, counter)
        if last_error is not None:
            raise last_error
        raise RuntimeError(
            f"{label}: the prompt does not fit the reflection model's context "
            f"window ({window} tokens including a {self.max_tokens}-token output "
            f"reserve) even with the trajectories cut to the minimum. Shorten the "
            f"parent strategy (INITIAL_PROMPT / MAX_PROMPT_LENGTH) or use a "
            f"reflection model with a larger window.")

    def reflect_npo(self, window: list,
                    kb_patterns: Optional[list[str]] = None) -> str:
        """NPO teacher revision (arXiv:2608.27266 Algorithm 1, step 6).

        window: list of (Strategy, list[Trace], val_score) tuples, oldest first
        (the sliding window of the W most recent iterations). The teacher sees
        each version's full prompt text, rollout traces with per-example
        rewards, and the version's validation score, then writes the next
        prompt version as a complete replacement.

        Per-version rollout display is capped at pattern_max_traces examples
        to keep the teacher context bounded; the remaining examples are
        summarized by counts. reflect_wrong_only filtering applies through
        _build_diagnostic_feedback (orthogonal mechanism).

        cross_aware_gen=True 时调用方应传入 kb_patterns（KB 已有规律文本），
        教师提示据此避免与 KB 规律重复（方法论/实例级分工）。
        """
        sys = ("You are an expert prompt engineer. Return ONLY the new instruction text.")
        return self._call_with_context_retry(
            sys, lambda scale, keep: self._render_npo_teacher(window, kb_patterns, scale, keep),
            label="NPO teacher revision")

    def _render_npo_teacher(self, window: list, kb_patterns: Optional[list[str]],
                            scale: float, keep: Optional[int]):
        """渲染 NPO 教师提示，返回 (prompt, 组成部分)；窗口内所有版本的轨迹共享一个预算。"""
        fixed_all = "\n".join(s.text for s, _, _ in window)
        shown_all = []
        for _, traces, _ in window:
            shown = traces[: self.pattern_max_traces]
            if keep:
                shown = shown[: max(1, len(shown) // keep)]
            shown_all.append(shown)
        total_shown = sum(len(x) for x in shown_all)
        per_trace = (self._trace_budget(total_shown, fixed_all, self._token_counter())
                     if total_shown else None)
        if per_trace is not None:
            per_trace = max(128, int(per_trace * scale))
        sections = []
        for v, ((strategy, traces, val_score), shown) in enumerate(zip(window, shown_all), start=1):
            n_ok = sum(1 for t in traces if t.result.correct)
            omitted = len(traces) - len(shown)
            section = (
                f"=== Prompt version {v} (validation score P({v}) = {val_score:.3f}) ===\n"
                f"Prompt text:\n```\n{strategy.text}\n```\n\n"
                f"Rollouts for version {v} ({n_ok}/{len(traces)} correct):\n"
                f"{self._build_diagnostic_feedback(shown, per_trace=per_trace, scale=1.0, count=self._token_counter())}\n"
            )
            if omitted > 0:
                section += f"({omitted} more rollouts omitted for brevity)\n"
            sections.append(section)

        teacher_prompt = (
            f"You are a reflection model optimizing an agent's instruction.\n\n"
            f"Below is the recent optimization history: each prompt version, "
            f"the rollouts it produced (with per-example correctness), and its "
            f"validation score. Versions are listed oldest first.\n\n"
            + "\n".join(sections) +
            f"\n---\n"
            f"Your task: write the NEXT version of the instruction.\n\n"
            f"Use the full history:\n"
            f"1. Identify what changed between versions and how validation "
            f"scores responded — keep the changes that helped, revert or fix "
            f"the ones that hurt.\n"
            f"2. Diagnose the failure modes visible in the latest rollouts "
            f"(reasoning gaps, format issues, missing verification).\n"
            f"3. Encode generalizable problem-solving heuristics that the "
            f"current instruction omits.\n\n"
            f"Provide the new instruction within ``` blocks.\n"
            f"The new instruction must be a complete replacement (not a diff "
            f"or patch). Do NOT include explanations — only the new instruction."
            f"{self._strategy_awareness_note(kb_patterns)}"
        )
        return teacher_prompt, {"prompt versions": fixed_all, "traces": "\n".join(sections)}

    # ---- 阶段二：单题动态归纳 ----
    def extract_pattern_from_question(self, question: str) -> Example:
        """对未命中的测试问题临时归纳一条短期规律（动态学习机制）。"""
        text = self._call_llm(
            system="Distill one reusable problem-solving takeaway from this single problem.",
            user=question,
        )
        ex = Example(text=text, polarity=+1, permanent=False)
        ex.embedding = self.embedder.embed(text)
        return ex
