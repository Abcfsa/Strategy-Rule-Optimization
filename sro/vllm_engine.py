# -*- coding: utf-8 -*-
"""进程内 vLLM 引擎（TASK_IS_VLLM / REFLECT_IS_VLLM = true 时用）。

与 RL 评测的 vllm serve 子进程不同：这里用 vllm.LLM 离线引擎在本进程
加载模型，chat() 接口与 _OpenAIClient 对齐，TaskLM / ReflectionLM 不改。
同一模型路径只建一次引擎（task 与 reflection 的模型字符串相同时共享）。

模块级导入只有标准库；vllm 在 get_engine 函数体内导入——开关全 false
的进程不 import vllm（与 sro.rl 的重依赖约定一致）。

已知未完成（见 memory sro-vllm-only-match-chain）：
  - thinking_budget > 0 的两段式预算未实现：本客户端打 [WARN] 后按
    预算 0 处理（思考+答案总量仍受 max_tokens 封顶）。
  - 同模型判定按字符串相等：同一权重的 HF id 与本地快照路径会被当成
    两个模型。约定 TASK_MODEL / REFLECTION_MODEL 写同一个字符串。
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
        self._budget_warned = False

    def chat(self, model: str, system: str, user: str, *,
             temperature: float, max_tokens: int,
             enable_thinking: bool, thinking_budget: int = 0,
             max_context_len: int = 0, extra_params: str = "",
             timeout: float = None) -> str:
        from vllm import SamplingParams
        if thinking_budget > 0 and not self._budget_warned:
            print("[WARN] in-process vLLM client does not implement the "
                  "two-pass thinking budget yet; thinking_budget="
                  f"{thinking_budget} ignored (total output still capped "
                  "by max_tokens)")
            self._budget_warned = True
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        outs = self._engine.chat(
            messages, sampling_params=sp, use_tqdm=False,
            chat_template_kwargs={"enable_thinking": bool(enable_thinking)})
        return outs[0].outputs[0].text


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
