# -*- coding: utf-8 -*-
"""进程内 vLLM 引擎（TASK_IS_VLLM / REFLECT_IS_VLLM = true 时用）。

与 RL 评测的 vllm serve 子进程不同：这里用 vllm.LLM 离线引擎在本进程
加载模型，chat() 接口与 _OpenAIClient 对齐，TaskLM / ReflectionLM 不改。
同一模型路径只建一次引擎（task 与 reflection 的模型字符串相同时共享）。

模块级导入只有标准库；vllm 在 get_engine 函数体内导入——开关全 false
的进程不 import vllm（与 sro.rl 的重依赖约定一致）。

思考预算：enable_thinking 且 0 < thinking_budget < max_tokens 时走
两段式（_chat_budget），与 HTTP 路径的 _chat_vllm_budget 同语义。
"""
from __future__ import annotations

import atexit
import gc
from typing import Optional

# 引擎/客户端缓存：key = 模型路径字符串。task/reflection 同路径 → 同一个 LLM。
_ENGINES: dict = {}
_CLIENTS: dict = {}


def get_engine(model_path: str, *, gpu_memory_utilization: float,
               max_model_len: Optional[int], quantization: str = ""):
    """按路径取（或首次创建）vllm.LLM 离线引擎。

    vllm 未安装时抛带安装指引的 RuntimeError（不静默回退占位——
    用户显式要求进程内加载，装不上应当立刻报错）。
    """
    from .model_path import canonical_model_key, resolve_model_path
    model_path = resolve_model_path(model_path)
    key = (canonical_model_key(model_path), quantization)
    if key in _ENGINES:
        return _ENGINES[key]
    # FlashInfer 采样器的 JIT 编译需要新 nvcc；系统 nvcc 太旧时预热即
    # 失败（nvcc fatal: Unknown option '--compress-mode=size'，真机
    # 26.11.30 与 26.12.02 两次同根因）。vllm serve 子进程由
    # serving.serve_environment 注入该变量；进程内引擎在主进程建，
    # 这里同样兜底（用户显式设过的以用户为准）。须在 import vllm 前设。
    import os
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    try:
        from vllm import LLM
    except ImportError as e:
        raise RuntimeError(
            "TASK_IS_VLLM/REFLECT_IS_VLLM=true needs the vllm package in "
            "this process; install the pinned stack with "
            "pip install -r requirements-rl-cu129.txt (driver < 580) "
            "or requirements-rl.txt") from e
    kwargs = dict(model=model_path,
                  gpu_memory_utilization=gpu_memory_utilization,
                  trust_remote_code=True)
    if max_model_len:
        kwargs["max_model_len"] = max_model_len
    if quantization:
        # bitsandbytes 在线量化还要 load_format=bitsandbytes（新版 vLLM
        # 设 quantization 会自动带上，显式写不随版本漂移）
        kwargs["quantization"] = quantization
        if quantization == "bitsandbytes":
            kwargs["load_format"] = "bitsandbytes"
    engine = LLM(**kwargs)
    _ENGINES[key] = engine
    atexit.register(shutdown_engines)      # 进程退出时释放显存
    return engine


# EXTRA_PARAMS 里直接进 SamplingParams 的采样字段（与 HTTP 路径白名单
# 对应的离线子集）。model/tools/stream 等 HTTP 专属字段忽略；
# temperature/max_tokens 以函数参数为准，extra 里写了也覆盖（同 HTTP 语义）。
_SAMPLING_FIELDS = (
    "temperature", "max_tokens", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty",
    "seed", "stop", "stop_token_ids", "n", "best_of",
    "min_tokens", "skip_special_tokens", "logprobs",
)


def _sampling_overrides(extra_params: str) -> dict:
    """解析 EXTRA_PARAMS JSON，取采样字段；非法 JSON 打告警返回空（同 HTTP）。"""
    import json
    if not extra_params or not extra_params.strip():
        return {}
    try:
        override = json.loads(extra_params)
    except json.JSONDecodeError as e:
        print(f"  [WARNING] Invalid EXTRA_PARAMS JSON: {e}")
        return {}
    if not isinstance(override, dict):
        return {}
    return {k: v for k, v in override.items() if k in _SAMPLING_FIELDS}


_NO_TOKENIZER = object()      # 还没尝试过取 tokenizer 的标记


class VllmInProcessClient:
    """包一个离线引擎，接口对齐 _OpenAIClient.chat。

    is_real=True：TaskLM 走真实分支。backend="vllm"：语义标记。
    离线引擎不需要 HTTP 重试 / 代理 / 流式聚合；思考开关经
    chat_template_kwargs 传给聊天模板，输出全文（含 think 段）
    就是完整轨迹，不需要 reasoning 字段重组。
    """

    is_real = True
    backend = "vllm"

    def __init__(self, engine, model_path: str) -> None:
        self._engine = engine
        self._model_path = model_path
        self._tok = _NO_TOKENIZER

    def _tokenizer(self):
        """引擎的 tokenizer；取不到返回 None（只尝试一次）。

        不同 vLLM 版本暴露的位置不同（LLM.get_tokenizer() / LLM.tokenizer /
        llm_engine.get_tokenizer()），逐个试；任何失败都退回 None，调用方
        改用粗估，不影响正常调用。
        """
        if self._tok is _NO_TOKENIZER:
            self._tok = None
            engine = self._engine
            getters = (
                lambda: engine.get_tokenizer(),
                lambda: engine.tokenizer,
                lambda: engine.llm_engine.get_tokenizer(),
            )
            for getter in getters:
                try:
                    tok = getter()
                except Exception:
                    continue
                if tok is not None:
                    self._tok = tok
                    break
        return self._tok

    def token_count(self, text: str) -> Optional[int]:
        """真实 tokenizer 的 token 数（不含聊天模板）；没有 tokenizer 时返回 None。

        反思 prompt 的上下文预算靠它：按字符粗估在真机上连错两次
        （2026-12-10/11），轨迹截到很短仍然溢出。
        """
        tok = self._tokenizer()
        if tok is None:
            return None
        try:
            return len(tok.encode(text, add_special_tokens=False))
        except Exception:
            return None

    def chat(self, model: str, system: str, user: str, *,
             temperature: float, max_tokens: int,
             enable_thinking: bool, thinking_budget: int = 0,
             max_context_len: int = 0, extra_params: str = "",
             timeout: float = None) -> str:
        from vllm import SamplingParams
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        extra = _sampling_overrides(extra_params)
        if enable_thinking and 0 < thinking_budget < max_tokens:
            return self._chat_budget(messages, temperature, max_tokens,
                                     thinking_budget, extra)
        sp_kw = dict(temperature=temperature, max_tokens=max_tokens)
        sp_kw.update(extra)
        sp = SamplingParams(**sp_kw)
        outs = self._engine.chat(
            messages, sampling_params=sp, use_tqdm=False,
            chat_template_kwargs={"enable_thinking": bool(enable_thinking)})
        return outs[0].outputs[0].text

    def _chat_budget(self, messages: list, temperature: float,
                     total: int, budget: int,
                     extra: Optional[dict] = None) -> str:
        """两段式思考预算（与 _OpenAIClient._chat_vllm_budget 同语义）。

        第一段 max_tokens=budget 只给思考空间；自然收尾（finish!=length）
        直接返回。超预算则第二段 continue_final_message 从 assistant
        前缀续写：已有思考 + Qwen3 官方收尾指令 + </think> 闭合，模型
        跳过思考直接产答案，答案空间 = max(256, total - budget) 有保证。

        离线引擎没有 reasoning parser，思考留在输出文本的 <think> 段里；
        前缀的换行归一化与 HTTP 路径相同（Qwen3 模板渲染会去掉 think
        段首尾换行，continue_final_message 校验要求前缀原样出现在渲染
        结果里）。
        """
        from vllm import SamplingParams
        from .llm import _OpenAIClient
        extra = dict(extra or {})
        extra.pop("max_tokens", None)      # 两段式的 token 预算由本函数控制
        extra.pop("n", None)               # 两段式只取单条轨迹
        extra.pop("best_of", None)
        sp1 = SamplingParams(temperature=temperature, max_tokens=budget, **extra)
        out1 = self._engine.chat(
            messages, sampling_params=sp1, use_tqdm=False,
            chat_template_kwargs={"enable_thinking": True})[0].outputs[0]
        text1 = out1.text
        if getattr(out1, "finish_reason", None) != "length":
            return text1                     # 思考自然收尾（或答案已出）
        # 超预算：取 <think> 段（</think> 已出现时丢弃其后的半截答案，
        # 与 HTTP 路径一致——答案由第二段重新生成）
        body = text1.split("<think>", 1)[-1]
        thinking = body.split("</think>", 1)[0]
        hint = _OpenAIClient._QWEN3_BUDGET_HINT
        norm = (thinking.strip("\n") + "\n" + hint).strip("\n")
        prefix = "<think>\n" + norm + "\n</think>\n\n"
        msgs2 = messages + [{"role": "assistant", "content": prefix}]
        sp2 = SamplingParams(temperature=temperature,
                             max_tokens=max(256, total - budget), **extra)
        out2 = self._engine.chat(
            msgs2, sampling_params=sp2, use_tqdm=False,
            continue_final_message=True, add_generation_prompt=False,
            chat_template_kwargs={"enable_thinking": False})[0].outputs[0]
        return prefix + out2.text


def get_client(model_path: str, *, gpu_memory_utilization: float,
               max_model_len: Optional[int],
               quantization: str = "") -> VllmInProcessClient:
    """按路径取客户端；同一份权重复用同一客户端（也就复用同一引擎）。

    路径先归一化（canonical_model_key：表层缓存目录→快照目录→realpath），
    task 写表层目录、reflection 写快照目录也认出是同一份权重。
    缓存 key 含量化方式：同一路径不同量化视为不同引擎（先 bf16 后
    4-bit 的对照实验不会错拿缓存）。
    """
    from .model_path import canonical_model_key, resolve_model_path
    key = (canonical_model_key(model_path), quantization)
    if key not in _CLIENTS:
        resolved = resolve_model_path(model_path)
        _CLIENTS[key] = VllmInProcessClient(
            get_engine(resolved,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len,
                       quantization=quantization),
            resolved)
    return _CLIENTS[key]


def shutdown_engines() -> None:
    """释放全部引擎（atexit / 显式调用均可，重复安全）。

    vllm.LLM 没有公开 close；沿 engine_core.shutdown() 停子进程，
    再断引用 + gc + 清 CUDA 缓存（与 sro.rl.trainer 的三步同法）。
    任何失败只打告警，不抛（atexit 路径上不得炸）。
    """
    for engine in _ENGINES.values():
        core = getattr(getattr(engine, "llm_engine", None), "engine_core", None)
        shutdown = getattr(core, "shutdown", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception as e:
                print(f"[WARN] failed to shut down in-process vLLM engine: {e}")
    _ENGINES.clear()
    _CLIENTS.clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
