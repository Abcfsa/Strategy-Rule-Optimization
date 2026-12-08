"""配置加载：从 .env 读取，缺省用内置默认值。

优先级：环境变量 > .env 文件 > 本文件 DEFAULTS。
密钥只在 OPENAI_API_KEY，不入代码、不入库（见 .gitignore）。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

# 可选依赖：python-dotenv。无则降级为仅读环境变量。
try:
    from dotenv import load_dotenv
    _HAS_DOTENV = True
except Exception:
    _HAS_DOTENV = False


DEFAULTS = {
    "OPENAI_BASE_URL": "https://api.openai.com/v1",
    "OPENAI_API_KEY": "",
    "REFLECTION_BASE_URL": "",  # 空 = 继承 OPENAI_BASE_URL
    "REFLECTION_API_KEY": "",   # 空 = 继承 OPENAI_API_KEY
    "TASK_MODEL": "gpt-4o-mini",
    "REFLECTION_MODEL": "gpt-4o-mini",
    "TASK_TIMEOUT": "200",
    "REFLECTION_TIMEOUT": "60",
    # ---- API 调用参数（task / reflection 各一套，移植自 gepa_aime_v2.py）----
    "TASK_TEMPERATURE": "0.0",
    "REFLECTION_TEMPERATURE": "0.7",
    "TASK_MAX_TOKENS": "4096",
    "REFLECTION_MAX_TOKENS": "2048",
    "TASK_ENABLE_THINKING": "false",
    "REFLECTION_ENABLE_THINKING": "false",
    # 端点是 vLLM：true 时客户端按 vLLM 协议处理（思考开关走
    # chat_template_kwargs、思考预算两段式、reasoning 字段重组），
    # 不再按 base_url 嗅探。false 时维持 auto 嗅探，行为与旧版一致。
    "TASK_IS_VLLM": "false",
    "REFLECT_IS_VLLM": "false",
    # 进程内 vLLM 引擎参数（仅上面开关为 true 时生效）：
    # 显存占比 0.45——单引擎默认值；task/reflection 是两个不同模型时
    # 两个引擎各拿这个份额（0.45×2=0.9，同卡放得下）。同机还要跑别的
    # 进程时调低。上下文 0=用模型 config 默认。
    "SRO_VLLM_GPU_MEM_UTIL": "0.45",
    "SRO_VLLM_MAX_MODEL_LEN": "0",
    # 进程内引擎的量化方式（空=不量化，bf16 原样加载）。可选值：
    #   bitsandbytes = 加载时在线 4-bit NF4（权重不用预处理，需 pip install bitsandbytes）
    #   awq / gptq / fp8 = 需要已量化好的权重目录（vLLM 也会从 config 自动识别，
    #                      显式写可避免识别失败）；fp8 需 Hopper 及以上（A800 不支持）
    #   awq_marlin / gptq_marlin = 对应 kernel 的加速变体（同样要量化权重）
    "SRO_VLLM_QUANTIZATION": "",
    # 思考预算（仅 vLLM 端点生效；0=不限制，max_tokens 为总量上限）
    # >0 且 < max_tokens 时走两段式：思考段封顶 budget，超预算注入官方
    # 提前收尾指令强制出答案（Qwen3 budget 机制的客户端实现）
    "TASK_THINKING_BUDGET": "0",
    "REFLECTION_THINKING_BUDGET": "0",
    "TASK_MAX_CONTEXT_LEN": "0",
    "REFLECTION_MAX_CONTEXT_LEN": "0",
    "EXTRA_PARAMS": "",
    # ---- 实验参数（数据规模 / 训练轮次 / 开关）----
    "N_TRAIN": "50",
    "N_VAL": "30",
    "N_TEST": "150",
    "N_ITERS": "3",
    "SEED": "42",
    "DYNAMIC_LEARNING": "true",
    "EXTRACT_PATTERNS_ON_REJECT": "false",  # GEPA: prompt 被拒绝时是否仍提取 patterns
    # ---- 进化模式参数（classic / gepa / npo）----
    "EVO_MODE": "classic",
    "TRAIN_RETRIEVE_CTX": "true",
    "MAX_METRIC_CALLS": "150",
    "MINIBATCH_SIZE": "8",
    "MAX_PROMPT_LENGTH": "2000",
    # ---- NPO 专属（仅 EVO_MODE=npo 生效）----
    "NPO_WINDOW": "2",  # 滑动窗口 W：教师可见的最近版本数；1=无记忆单轮反思
    # ---- API 重试（服务端临时故障自动重试）----
    "MAX_RETRIES": "3",           # 0=不重试；可重试错误（5xx/连接/限流/超时）的最大重试次数
    "RETRY_BACKOFF_BASE": "2",    # 指数退避基数（秒），实际等待 base^attempt × (1±0.25 抖动)
    # ---- 短期规律生成 ----
    "PATTERN_GEN_MODE": "basic",  # basic=现状(每reflect最多6条) / rich=多角度+聚类(每reflect最多~35条)
    "PATTERN_MAX_TRACES": "8",    # rich 模式：wrong/correct 各取的最大 trace 数
    "PATTERN_DEDUP_THRESHOLD": "0.0",  # >0 时规律入库前与已有规律 cosine>=阈值则跳过(去重)；rich 建议 0.92
    # ---- 反思样本来源 ----
    "REFLECT_WRONG_ONLY": "false",  # true=STEVE式错误驱动：只用错误轨迹反思；false=错误+正确都用
    # ---- 跨感知生成（反思提示互相注入对方状态）----
    "CROSS_AWARE_GEN": "false",  # true=pattern提示看当前策略、strategy提示看KB规律（分工去重）
    # 非空=替代默认起始 prompt（如 GEPA 原版 INITIAL_WRITER_PROMPT）
    "INITIAL_PROMPT": "",
    # ---- STEVE 正则化验证（第二机制）----
    "REGULARIZED_VERIFY": "false",  # true=GEPA候选接受前加保留集回归门控(λ_t=1.5+0.1(t-1))
    # ---- 测试时匹配方法 ----
    # vector=纯cosine / llm=向量粗召回+LLM精选 / random=粗召回后随机抽k（消融）
    # / none=不注入pattern且关动态学习（纯策略硬答）。
    # 加号链（如 llm+random+none）= 训练一次后按序逐模式各评一遍 test。
    # 训练后对照：还原训练前的 prompt，只用 pattern 辅助评测（空=不跑）。
    # 取值同 TEST_MATCH_METHOD（vector/llm/random，可加号链；none 无意义——
    # 还原 prompt 又不注入 pattern 就是 Phase 0 重跑）。
    "ONLY_PATTERN_RERUN": "",
    "TEST_MATCH_METHOD": "vector",
    "LLM_MATCH_RECALL_K": "10",     # llm 模式：向量粗召回的候选数（LLM 从中判断哪些真正适用）
    "RANDOM_MATCH_RECALL_N": "10",  # random 模式：粗召回候选数 N（从中随机抽 TOP_K 条注入）
    "MATCH_JUDGE_MODEL": "",        # llm 精选用的模型；空=继承 REFLECTION_MODEL
    # ---- 检索 / 匹配 ----
    "EMBED_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
    "EMBED_DIM": "384",
    "MATCH_THRESHOLD": "0.6",
    "TOP_K": "3",
    "GSM8K_PATH": "",
    "MATH_PATH": "",
    # MATH（不含 MATH-500）最低难度：0=不筛选；1-5=只保留 level >= 该值的题，
    # 先筛池再划分（train/val/test 三集都筛），--gepa-split 下同样生效
    "MATH_MIN_LEVEL": "0",
    "MATH500_PATH": "",
    "HOTPOTQA_PATH": "",
    "AIME_PATH": "",
    "IFBENCH_PATH": "",
    "LIVEBENCH_PATH": "",
    "PUPA_PATH": "",        # 可指到具体 csv（如 PUPA_TNB.csv）；空=默认 PUPA_New.csv
    "GEPA_SPLIT": "false",
    # ---- RL 模式（--rl-mode rl_only；RL_MODE=off 时以下全部不生效）----
    "RL_MODE": "off",
    "RL_MODEL_PATH": "",            # 本地权重目录或 HF id
    "RL_STEPS": "20",               # 优化器步数
    "RL_PROMPTS_PER_STEP": "8",     # 每步采样的题目数
    "RL_GROUP_SIZE": "8",           # 每题采样数
    "RL_LEARNING_RATE": "2e-5",
    "RL_LORA_RANK": "16",
    "RL_MAX_COMPLETION_TOKENS": "512",
    "RL_TEMPERATURE": "1.0",        # 采样温度
    "RL_BETA": "0.0",               # KL 系数，0=不加载参考模型
    "RL_LOSS_TYPE": "dapo",
    "RL_USE_VLLM": "true",          # 训练时用 vLLM 采样；false=transformers 生成
    "RL_VLLM_GPU_MEM_UTIL": "0.25", # 训练进程里 vLLM 的显存占比
    "RL_EVAL_GPU_MEM_UTIL": "0.9",  # 评测端点（vllm serve）的显存占比上限，起服务前按空闲显存收缩
    "RL_PORT": "8000",              # 评测端点的端口
    "RL_GRPO_OVERRIDES": "{}",      # JSON，透传给 GRPOConfig
}


def _parse_bool(s: str) -> bool:
    """宽松布尔解析：1/true/yes/on → True，其余 False。"""
    return str(s).strip().lower() in ("1", "true", "yes", "on")


def _parse_math_min_level(s: str) -> int:
    """MATH_MIN_LEVEL：0（不筛选）或 1-5（MATH 官方难度级）。非法即 ValueError。"""
    try:
        v = int(str(s).strip())
    except ValueError:
        raise ValueError(
            f"MATH_MIN_LEVEL: must be an integer 0-5 (got {s!r})") from None
    if not 0 <= v <= 5:
        raise ValueError(
            f"MATH_MIN_LEVEL: must be in 0-5, 0=no filtering (got {v})")
    return v


def _parse_grpo_overrides(s: str) -> dict:
    """RL_GRPO_OVERRIDES 的 JSON 解析；不合法时抛带字段名的 ValueError。"""
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        raise ValueError(f"RL_GRPO_OVERRIDES: invalid JSON ({e})") from e


@dataclass
class Config:
    openai_base_url: str
    openai_api_key: str
    reflection_base_url: str  # 反思模型端点（空则继承 openai_base_url）
    reflection_api_key: str   # 反思模型密钥（空则继承 openai_api_key）
    task_model: str
    reflection_model: str
    task_timeout: float
    reflection_timeout: float
    # API 调用参数（task / reflection 各一套）
    task_temperature: float
    reflection_temperature: float
    task_max_tokens: int
    reflection_max_tokens: int
    task_enable_thinking: bool
    reflection_enable_thinking: bool
    task_is_vllm: bool
    reflect_is_vllm: bool
    sro_vllm_gpu_mem_util: float
    sro_vllm_max_model_len: int
    sro_vllm_quantization: str
    task_thinking_budget: int
    reflection_thinking_budget: int
    task_max_context_len: int
    reflection_max_context_len: int
    extra_params: str
    # 实验参数
    n_train: int
    n_val: int
    n_test: int
    n_iters: int
    seed: int
    dynamic_learning: bool
    extract_patterns_on_reject: bool
    evo_mode: str
    train_retrieve_ctx: bool
    max_metric_calls: int
    minibatch_size: int
    max_prompt_length: int
    npo_window: int
    # API 重试
    max_retries: int
    retry_backoff_base: float
    # 短期规律生成
    pattern_gen_mode: str
    pattern_max_traces: int
    pattern_dedup_threshold: float
    # 反思样本来源
    reflect_wrong_only: bool
    # 跨感知生成
    cross_aware_gen: bool
    initial_prompt: str
    # STEVE 正则化验证门控
    regularized_verify: bool
    # 测试时匹配方法
    test_match_method: str
    only_pattern_rerun: str
    llm_match_recall_k: int
    random_match_recall_n: int
    match_judge_model: str
    embed_model: str
    embed_dim: int
    match_threshold: float
    top_k: int
    gsm8k_path: str = ""
    math_path: str = ""
    math_min_level: int = 0     # MATH（不含 math500）最低难度，0=不筛选
    math500_path: str = ""
    hotpotqa_path: str = ""
    aime_path: str = ""
    ifbench_path: str = ""
    livebench_path: str = ""
    pupa_path: str = ""
    gepa_split: bool = False
    # RL 模式（--rl-mode rl_only；off=完全维持现状，以下字段不生效）
    rl_mode: str = "off"
    rl_model_path: str = ""     # 本地权重目录或 HF id
    rl_steps: int = 20          # 优化器步数
    rl_prompts_per_step: int = 8    # 每步采样的题目数
    rl_group_size: int = 8          # 每题采样数
    rl_learning_rate: float = 2e-5
    rl_lora_rank: int = 16
    rl_max_completion_tokens: int = 512
    rl_temperature: float = 1.0     # 采样温度
    rl_beta: float = 0.0            # KL 系数，0=不加载参考模型
    rl_loss_type: str = "dapo"
    rl_use_vllm: bool = True        # 训练时用 vLLM 采样；False=transformers 生成
    rl_vllm_gpu_mem_util: float = 0.25  # 训练进程里 vLLM 的显存占比
    rl_eval_gpu_mem_util: float = 0.9   # 评测端点（vllm serve）的显存占比上限（起服务前按空闲显存收缩）
    rl_port: int = 8000             # 评测端点的端口
    rl_grpo_overrides: dict = field(default_factory=dict)  # 透传给 GRPOConfig

    @property
    def has_api_key(self) -> bool:
        return bool(self.openai_api_key) and not self.openai_api_key.startswith("sk-your")

    @classmethod
    def load(cls) -> "Config":
        if _HAS_DOTENV:
            load_dotenv()  # 默认从 ./.env 读
        g = lambda k: os.getenv(k, DEFAULTS[k])

        # 加载基础配置
        openai_base_url = g("OPENAI_BASE_URL")
        openai_api_key = g("OPENAI_API_KEY")

        # 反思端点：显式配置优先，否则继承主端点
        reflection_base_url = g("REFLECTION_BASE_URL") or openai_base_url
        reflection_api_key = g("REFLECTION_API_KEY") or openai_api_key

        return cls(
            openai_base_url=openai_base_url,
            openai_api_key=openai_api_key,
            reflection_base_url=reflection_base_url,
            reflection_api_key=reflection_api_key,
            task_model=g("TASK_MODEL"),
            reflection_model=g("REFLECTION_MODEL"),
            task_timeout=float(g("TASK_TIMEOUT")),
            reflection_timeout=float(g("REFLECTION_TIMEOUT")),
            task_temperature=float(g("TASK_TEMPERATURE")),
            reflection_temperature=float(g("REFLECTION_TEMPERATURE")),
            task_max_tokens=int(g("TASK_MAX_TOKENS")),
            reflection_max_tokens=int(g("REFLECTION_MAX_TOKENS")),
            task_enable_thinking=_parse_bool(g("TASK_ENABLE_THINKING")),
            reflection_enable_thinking=_parse_bool(g("REFLECTION_ENABLE_THINKING")),
            task_is_vllm=_parse_bool(g("TASK_IS_VLLM")),
            reflect_is_vllm=_parse_bool(g("REFLECT_IS_VLLM")),
            sro_vllm_gpu_mem_util=float(g("SRO_VLLM_GPU_MEM_UTIL")),
            sro_vllm_max_model_len=int(g("SRO_VLLM_MAX_MODEL_LEN")),
            sro_vllm_quantization=g("SRO_VLLM_QUANTIZATION").strip(),
            task_thinking_budget=int(g("TASK_THINKING_BUDGET")),
            reflection_thinking_budget=int(g("REFLECTION_THINKING_BUDGET")),
            task_max_context_len=int(g("TASK_MAX_CONTEXT_LEN")),
            reflection_max_context_len=int(g("REFLECTION_MAX_CONTEXT_LEN")),
            extra_params=g("EXTRA_PARAMS"),
            n_train=int(g("N_TRAIN")),
            n_val=int(g("N_VAL")),
            n_test=int(g("N_TEST")),
            n_iters=int(g("N_ITERS")),
            seed=int(g("SEED")),
            dynamic_learning=_parse_bool(g("DYNAMIC_LEARNING")),
            extract_patterns_on_reject=_parse_bool(g("EXTRACT_PATTERNS_ON_REJECT")),
            evo_mode=g("EVO_MODE"),
            train_retrieve_ctx=_parse_bool(g("TRAIN_RETRIEVE_CTX")),
            max_metric_calls=int(g("MAX_METRIC_CALLS")),
            minibatch_size=int(g("MINIBATCH_SIZE")),
            max_prompt_length=int(g("MAX_PROMPT_LENGTH")),
            npo_window=max(1, int(g("NPO_WINDOW"))),
            max_retries=int(g("MAX_RETRIES")),
            retry_backoff_base=float(g("RETRY_BACKOFF_BASE")),
            pattern_gen_mode=g("PATTERN_GEN_MODE"),
            pattern_max_traces=int(g("PATTERN_MAX_TRACES")),
            pattern_dedup_threshold=float(g("PATTERN_DEDUP_THRESHOLD")),
            reflect_wrong_only=_parse_bool(g("REFLECT_WRONG_ONLY")),
            cross_aware_gen=_parse_bool(g("CROSS_AWARE_GEN")),
            initial_prompt=g("INITIAL_PROMPT").strip(),
            regularized_verify=_parse_bool(g("REGULARIZED_VERIFY")),
            test_match_method=g("TEST_MATCH_METHOD"),
            only_pattern_rerun=g("ONLY_PATTERN_RERUN").strip(),
            llm_match_recall_k=int(g("LLM_MATCH_RECALL_K")),
            random_match_recall_n=int(g("RANDOM_MATCH_RECALL_N")),
            match_judge_model=g("MATCH_JUDGE_MODEL"),
            embed_model=g("EMBED_MODEL"),
            embed_dim=int(g("EMBED_DIM")),
            match_threshold=float(g("MATCH_THRESHOLD")),
            top_k=int(g("TOP_K")),
            gsm8k_path=g("GSM8K_PATH"),
            math_path=g("MATH_PATH"),
            math_min_level=_parse_math_min_level(g("MATH_MIN_LEVEL")),
            math500_path=g("MATH500_PATH"),
            hotpotqa_path=g("HOTPOTQA_PATH"),
            aime_path=g("AIME_PATH"),
            ifbench_path=g("IFBENCH_PATH"),
            livebench_path=g("LIVEBENCH_PATH"),
            pupa_path=g("PUPA_PATH"),
            gepa_split=_parse_bool(g("GEPA_SPLIT")),
            # RL 模式（默认 off：行为与旧版完全一致，也不导入 trl/peft/vllm）
            rl_mode=g("RL_MODE"),
            rl_model_path=g("RL_MODEL_PATH"),
            rl_steps=int(g("RL_STEPS")),
            rl_prompts_per_step=int(g("RL_PROMPTS_PER_STEP")),
            rl_group_size=int(g("RL_GROUP_SIZE")),
            rl_learning_rate=float(g("RL_LEARNING_RATE")),
            rl_lora_rank=int(g("RL_LORA_RANK")),
            rl_max_completion_tokens=int(g("RL_MAX_COMPLETION_TOKENS")),
            rl_temperature=float(g("RL_TEMPERATURE")),
            rl_beta=float(g("RL_BETA")),
            rl_loss_type=g("RL_LOSS_TYPE"),
            rl_use_vllm=_parse_bool(g("RL_USE_VLLM")),
            rl_vllm_gpu_mem_util=float(g("RL_VLLM_GPU_MEM_UTIL")),
            rl_eval_gpu_mem_util=float(g("RL_EVAL_GPU_MEM_UTIL")),
            rl_port=int(g("RL_PORT")),
            rl_grpo_overrides=_parse_grpo_overrides(g("RL_GRPO_OVERRIDES")),
        )

    def validate_rl(self) -> None:
        """进入 RL 流程（训练 / 评测）前调用；不合法即抛 ValueError 快速失败。

        消息格式 "<环境变量名>: <原因>"。RL_MODE=off 时不调用本方法，
        不影响既有流程。
        """
        # 模式开关本身先校验：拼错的取值（如 rlonly）会静默走 RL 路径
        if self.rl_mode not in ("off", "rl_only", "sro_then_rl"):
            raise ValueError(
                "RL_MODE: must be 'off', 'rl_only' or 'sro_then_rl' "
                f"(got '{self.rl_mode}')")
        # 模型路径：RL 模式靠 Qwen3 聊天模板的 enable_thinking 选项关思考
        # （见 _OpenAIClient.build_api_kwargs），所以只支持 Qwen 系模型。判据是
        # 整条路径或 HF id 里含 qwen / qwq。不能只看最后一段——HuggingFace 缓存
        # 目录的最后一段是提交哈希（…/models--Qwen--Qwen3-1.7B/snapshots/<hash>/），
        # 真机上按最后一段判会把合法的缓存路径拒掉。
        if not self.rl_model_path:
            raise ValueError(
                "RL_MODEL_PATH: must be a local weight directory or HF id; "
                "the RL mode switches thinking off through the Qwen3 chat "
                "template and only supports Qwen models")
        # HF 缓存表层目录（models--org--name）解析到快照目录：加载器
        # 要求目录里直接有 config.json，表层目录没有（见 sro/model_path）
        from .model_path import resolve_model_path
        self.rl_model_path = resolve_model_path(self.rl_model_path)
        path = self.rl_model_path.lower()
        if "qwen" not in path and "qwq" not in path:
            raise ValueError(
                "RL_MODEL_PATH: the RL mode switches thinking off through the "
                "Qwen3 chat template and only supports Qwen models, so the "
                f"path or HF id must contain 'qwen' (got '{self.rl_model_path}')")
        # 采样规模
        if self.rl_steps < 1:
            raise ValueError("RL_STEPS: must be >= 1")
        if self.rl_prompts_per_step < 1:
            raise ValueError("RL_PROMPTS_PER_STEP: must be >= 1")
        if self.rl_group_size < 2:
            raise ValueError(
                "RL_GROUP_SIZE: must be >= 2 (GRPO needs multiple samples "
                "per prompt to compare)")
        if self.rl_lora_rank < 1:
            raise ValueError("RL_LORA_RANK: must be >= 1")
        if self.rl_max_completion_tokens < 1:
            raise ValueError("RL_MAX_COMPLETION_TOKENS: must be >= 1")
        # 数值范围
        if self.rl_learning_rate <= 0:
            raise ValueError("RL_LEARNING_RATE: must be > 0")
        if self.rl_temperature <= 0:
            raise ValueError("RL_TEMPERATURE: must be > 0")
        if self.rl_beta < 0:
            raise ValueError(
                "RL_BETA: must be >= 0 (0 disables the reference model)")
        if not 0 < self.rl_vllm_gpu_mem_util < 1:
            raise ValueError("RL_VLLM_GPU_MEM_UTIL: must be in (0, 1)")
        if not 0 < self.rl_eval_gpu_mem_util < 1:
            raise ValueError("RL_EVAL_GPU_MEM_UTIL: must be in (0, 1)")
        if not 1024 <= self.rl_port <= 65535:
            raise ValueError("RL_PORT: must be in [1024, 65535]")


# 单例（懒加载：首次 import 即读 .env）
_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config.load()
    return _config
