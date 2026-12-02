# -*- coding: utf-8 -*-
"""TRL / peft 的参数组装与训练调用（本模块是唯一直接接触 trl / peft 的地方）。

RL_MODE=off 的进程不导入本模块。模块级导入只有标准库和 sro.rl.data
（sro.config 仅 TYPE_CHECKING），trl、peft 分别只在 train 和
build_lora_config 的函数体内导入，保证未装依赖的机器也能 import。
"""
from __future__ import annotations

import gc     # 标准库轻依赖，放模块级：flush_gpu_memory 经模块命名空间取 gc.collect，测试由此换入间谍
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from sro.rl.data import prompt_token_counts, to_hf_dataset

if TYPE_CHECKING:  # 仅注解用，运行时不导入
    from sro.config import Config

# RL_GRPO_OVERRIDES 不得覆盖的字段：它们决定采样规模、预算路径和思考开关。
# 采样数 = max_steps × prompts_per_step × group_size；generation_batch_size /
# steps_per_generation 由TRL 从 per_device_train_batch_size /
# gradient_accumulation_steps 派生，一并锁死。
PROTECTED_KEYS = frozenset({
    "max_steps",
    "generation_batch_size",
    "steps_per_generation",
    "num_generations",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "vllm_max_model_length",
    "output_dir",
    "seed",
    "chat_template_kwargs",
})

# 记入 algorithm 记录的 GRPOConfig 字段（算法口径，允许经 overrides 调整）。
# 字段名与 TRL 1.19 的 GRPOConfig 一一对应。
ALGORITHM_KEYS = (
    "loss_type",
    "scale_rewards",
    "beta",
    "num_iterations",
    "epsilon",
    "epsilon_high",
    "delta",
    "importance_sampling_level",
    "mask_truncated_completions",
    "temperature",
    "top_p",
    "learning_rate",
    "max_completion_length",
    "max_grad_norm",
    "lr_scheduler_type",
    "use_vllm",
    "vllm_importance_sampling_mode",
    "vllm_importance_sampling_correction",
    "vllm_gpu_memory_utilization",
    "vllm_max_model_length",
)

# 代码对照的 TRL 版本，以及能跑的最低版本。GRPOConfig 从 0.25 起才有
# chat_template_kwargs、0.26 起才有 vllm_max_model_length 和
# vllm_importance_sampling_mode，更旧的版本连参数都收不下（真机上装着 0.23.1
# 时报的是一条看不出原因的 TypeError）。0.26 到 1.19 之间的版本字段齐全，
# 但内部实现没有对照核过，只告警不拦。
TRL_TESTED_VERSION = "1.19.0"
TRL_MIN_VERSION = "0.26.0"


@dataclass
class TrainOutcome:
    """一次 GRPO 训练的结果，pipeline 据此写 summary 并落盘。"""
    adapter_dir: str
    steps: int
    rollouts: int
    final_reward: Optional[float]
    seconds: float
    algorithm: dict
    log_history: list[dict]
    max_prompt_tokens: int


def build_grpo_kwargs(cfg: Config, *, seed: int, output_dir: str,
                      max_model_len: Optional[int]) -> dict:
    """把 Config 组装成 GRPOConfig 的关键字参数（纯函数，不依赖 trl）。

    生成批量口径（TRL 1.19：未给 generation_batch_size / steps_per_generation
    时，steps_per_generation=gradient_accumulation_steps）：
    generation_batch_size = per_device_train_batch_size × num_processes ×
    steps_per_generation，单进程下即 group_size × prompts_per_step，一次优化
    器步恰好对应一批生成。注意 GRPOConfig 没有 max_prompt_length 字段（传了
    会 TypeError），prompt 长度由 vllm_max_model_length 兜底。
    """
    kwargs = {
        # 输出目录、随机种子与预算
        "output_dir": output_dir,
        "seed": seed,
        "max_steps": cfg.rl_steps,
        # 优化器：常数学习率、梯度裁剪、bf16 + 激活检查点（省显存）
        "learning_rate": cfg.rl_learning_rate,
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "max_grad_norm": 1.0,
        "bf16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        # 日志与落盘：每步记日志、不接训练面板、不存中间 checkpoint
        "logging_steps": 1,
        "report_to": [],
        "save_strategy": "no",
        # 采样规模：每步 prompts_per_step 题、每题 group_size 个采样
        "num_generations": cfg.rl_group_size,
        "per_device_train_batch_size": cfg.rl_group_size,
        "gradient_accumulation_steps": cfg.rl_prompts_per_step,
        # 生成参数：思考关闭，RL 采样与评测口径一致（全局约束）
        "temperature": cfg.rl_temperature,
        "top_p": 1.0,
        "max_completion_length": cfg.rl_max_completion_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        # 算法口径：DAPO loss、无 KL（不加载参考模型）、单轮 on-policy
        "loss_type": cfg.rl_loss_type,
        "beta": cfg.rl_beta,
        "num_iterations": 1,
        # vLLM 采样开关（colocate 等参数仅在开启时传入）
        "use_vllm": cfg.rl_use_vllm,
    }
    if cfg.rl_use_vllm:
        kwargs["vllm_mode"] = "colocate"
        kwargs["vllm_gpu_memory_utilization"] = cfg.rl_vllm_gpu_mem_util
        kwargs["vllm_max_model_length"] = max_model_len
    # 透传 overrides 前先做两道拦截，顺序不可换：先拦非 JSON 对象，
    # 否则不可迭代的值（如 JSON 数字）进下面的循环会抛 TypeError 而非
    # ValueError；再拦禁改字段（决定采样数和思考开关的预算键）。
    if not isinstance(cfg.rl_grpo_overrides, dict):
        raise ValueError(
            "RL_GRPO_OVERRIDES: must be a JSON object mapping GRPOConfig "
            f"fields to values (got {type(cfg.rl_grpo_overrides).__name__})")
    for key in cfg.rl_grpo_overrides:
        if key in PROTECTED_KEYS:
            raise ValueError(
                f"RL_GRPO_OVERRIDES: overriding '{key}' is not allowed "
                "(it fixes the rollout budget or the thinking switch)")
    kwargs.update(cfg.rl_grpo_overrides)
    return kwargs


def build_lora_config(cfg: Config) -> "peft.LoraConfig":
    """LoRA 配置：rank=rl_lora_rank、alpha=2×rank，挂到所有线性层。

    peft 在函数体内导入（全局约束：重依赖不进模块级）。
    """
    import peft

    return peft.LoraConfig(
        r=cfg.rl_lora_rank,
        lora_alpha=2 * cfg.rl_lora_rank,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )


def algorithm_record(grpo_config) -> dict:
    """从 GRPOConfig（或任何带同名字段的对象）取 ALGORITHM_KEYS 的字段。

    已安装的 TRL 没有某个字段时跳过它（版本之间字段有增减），不抛错。
    """
    return {key: getattr(grpo_config, key) for key in ALGORITHM_KEYS
            if hasattr(grpo_config, key)}


def version_tuple(version: str) -> tuple:
    """把 '0.23.1' / '1.19.0.dev4' 这样的版本号变成整数元组（取前三段）。"""
    import re
    return tuple(int(x) for x in re.findall(r"\d+", str(version))[:3])


def check_trl_version(trl_module) -> str:
    """返回已安装的 TRL 版本号；低于 TRL_MIN_VERSION 时抛 RuntimeError。

    错误信息里写明最低版本和装法。高于最低版本但不是对照过的版本时打一行
    英文告警后继续。
    """
    version = str(getattr(trl_module, "__version__", "") or "")
    if version_tuple(version) < version_tuple(TRL_MIN_VERSION):
        raise RuntimeError(
            f"RL_MODE=rl_only needs trl >= {TRL_MIN_VERSION} (this code was "
            f"written against trl {TRL_TESTED_VERSION}), but trl "
            f"{version or '<unknown version>'} is installed. Install the "
            f"pinned versions into a Python >= 3.11 environment with "
            f"pip install -r requirements-rl.txt (NVIDIA driver >= 580) or "
            f"pip install -r requirements-rl-cu129.txt (older drivers); then "
            f"run python scripts/rl_env_check.py")
    if version != TRL_TESTED_VERSION:
        print(f"[WARN] this code was written against TRL {TRL_TESTED_VERSION}; "
              f"found TRL {version} (not tested)")
    return version


def library_versions() -> dict:
    """已安装的 trl / vllm / peft / torch / transformers 版本；没装的记 None。

    写进训练结果，真机上的报错和结果文件才能对上是哪一套库跑出来的。
    """
    from importlib import metadata
    out: dict = {}
    for pkg in ("trl", "vllm", "peft", "torch", "transformers"):
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def shutdown_generation_engine(trainer) -> None:
    """释放第一步：显式停掉 TRL colocate 的 vLLM 引擎。

    TRL 1.19 没有公开的关闭 API，只能沿 trainer.vllm_generation.llm.
    llm_engine.engine_core 取 engine-core 客户端、调它公开的 shutdown()
    （vLLM 0.34 的 MPClient.shutdown）；不停的话引擎子进程要等 GC 才
    退，显存一直被占，vllm serve（默认要 90% 显存）就起不来。全程
    getattr 链防御：use_vllm 关闭时 trainer 上根本没有 vllm_generation
    属性。只停引擎、不碰 gc / CUDA——顺序见 train() 的 finally。
    """
    engine_core = getattr(getattr(getattr(getattr(
        trainer, "vllm_generation", None), "llm", None),
        "llm_engine", None), "engine_core", None)
    shutdown = getattr(engine_core, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception as e:
            print(f"[WARN] failed to shut down the colocated vLLM engine: {e}")


def flush_gpu_memory() -> None:
    """释放第三步：回收训练对象图并清空 CUDA 缓存（打印剩余显存）。

    必须在调用方断开 trainer 的最后强引用之后再调：gc.collect() 只有
    在没有强引用时才收得动训练对象图，torch.cuda.empty_cache() 只有在
    张量已释放时才归还缓存块——引用不断掉，这两步都是空转（复检在
    本机 CUDA 设备上实测过：先 flush 后断引用，256 MiB 一直预留）。

    torch 未安装（无 GPU 的开发机）或无 CUDA 时静默返回；
    synchronize / empty_cache / mem_get_info 的失败只打英文告警——
    本函数会在训练抛异常的路径上从 finally 里调用，任何失败都不得
    顶掉原始异常。GPU 机器上排查就看打印的这一行。
    """
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except Exception as e:
        print(f"[WARN] torch.cuda.synchronize() failed: {e}")
    try:
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[WARN] torch.cuda.empty_cache() failed: {e}")
        return
    try:
        free, total = torch.cuda.mem_get_info()
    except Exception as e:
        print(f"[WARN] torch.cuda.mem_get_info() failed: {e}")
        return
    print(f"[RL] GPU memory after training: "
          f"{free / (1 << 30):.2f} GiB free of {total / (1 << 30):.2f} GiB")


def train(model_path: str, rows: list[dict], reward_func,
          cfg: Config, *, seed: int, run_dir: str) -> TrainOutcome:
    """跑一次 LoRA GRPO 训练并保存 adapter，返回 TrainOutcome。

    trl 在函数体内导入。reward_func 是 make_correctness_reward 的返回值，
    TRL 会把数据集各列（gold / answer_type / dataset）按行对齐地传给它。

    训练与保存（成功或抛异常）结束后释放显存（try/finally）。释放顺序
    是关键（终审复检 C1）：停引擎 → 把本帧的 trainer 局部置 None（断掉
    最后强引用；正在传的 traceback 只保持帧对象，帧里的这个局部已经
    不再指向 trainer）→ gc 回收 + 清 CUDA 缓存。TrainOutcome 要的值在
    释放之前取尽（释放之后 trainer 不可再用）。
    """
    # 空 rows 守卫放在 import trl 之前：空数据集不该付出加载重依赖的代价
    # （不拦的话 max([]) 会抛一条没人看得懂的 ValueError）
    if not rows:
        raise ValueError(
            "train: rows is empty; GRPO needs at least one training prompt "
            "(check the train split / quotas)")
    # colocate 的 vLLM 引擎在主进程里建：FlashInfer 采样器的 JIT 需要
    # 新 nvcc，系统 nvcc 旧时预热即失败（--compress-mode=size）。与
    # serving.serve_environment / vllm_engine.get_engine 同一兜底，
    # 用户显式设过的以用户为准。须在 import trl（进而 vllm）之前设。
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import trl

    # 版本不对就直接停下并说明原因：更旧的 TRL 连下面的参数都收不下，
    # 报出来的是一条看不出原因的 TypeError。
    check_trl_version(trl)
    # 1. prompt token 数：vLLM 开启时按最长 prompt + 生成预算向上取整到
    #    128 的倍数作为上下文上限，否则不传（transformers 生成无需预算）
    counts = prompt_token_counts(model_path, rows)
    max_prompt_tokens = max(counts)
    if cfg.rl_use_vllm:
        budget = max_prompt_tokens + cfg.rl_max_completion_tokens
        max_model_len = -(-budget // 128) * 128   # 向上取整到 128 的倍数
    else:
        max_model_len = None

    # 2. 组装 GRPOConfig（trl 子目录放训练日志，adapter 单独落盘）
    grpo_config = trl.GRPOConfig(**build_grpo_kwargs(
        cfg, seed=seed, output_dir=os.path.join(run_dir, "trl"),
        max_model_len=max_model_len))

    # 3. 建 trainer：base 模型冻结，peft_config 注入 LoRA 只训 adapter
    trainer = trl.GRPOTrainer(
        model=model_path,
        reward_funcs=[reward_func],
        args=grpo_config,
        train_dataset=to_hf_dataset(rows),
        peft_config=build_lora_config(cfg),
    )

    # 4. 计时训练（只计 trainer.train()：gpu_seconds 口径不含 save_model），
    #    再把 adapter 存到 run_dir/adapter（PEFT 模型的 save_model 只落
    #    adapter 权重与配置，不落 base）。TrainOutcome 要的值在释放显存
    #    之前取尽，captured 带出来。
    adapter_dir = os.path.join(run_dir, "adapter")
    start = time.monotonic()
    captured: dict = {}
    try:
        trainer.train()
        captured["seconds"] = time.monotonic() - start
        trainer.save_model(adapter_dir)
        captured["steps"] = trainer.state.global_step
        captured["generation_batch_size"] = trainer.args.generation_batch_size
        captured["log_history"] = list(trainer.state.log_history)
        captured["algorithm"] = algorithm_record(trainer.args)
        captured["algorithm"]["library_versions"] = library_versions()
    finally:
        # 5. 释放显存（成功失败都执行）。三句顺序不可换：
        #    停引擎 → 断引用 → 回收清缓存。trainer 还被本帧局部（以及
        #    抛异常时 traceback 保持的帧）引用时，gc.collect() 收不动
        #    训练对象图、empty_cache() 也放不出它占的显存。
        shutdown_generation_engine(trainer)
        trainer = None      # 断掉最后强引用：本帧局部、helper 形参从此都不再持有
        flush_gpu_memory()

    # 6. 汇总：rollouts = 步数 × 每批生成数；reward 取最后一条带 reward
    #    键的日志条目（log_history 末尾是耗时汇总条，未必带 reward）
    steps = captured["steps"]
    rewards = [e["reward"] for e in captured["log_history"]
               if "reward" in e]
    return TrainOutcome(
        adapter_dir=adapter_dir,
        steps=steps,
        rollouts=steps * captured["generation_batch_size"],
        final_reward=rewards[-1] if rewards else None,
        seconds=captured["seconds"],
        algorithm=captured["algorithm"],
        log_history=captured["log_history"],
        max_prompt_tokens=max_prompt_tokens,
    )
