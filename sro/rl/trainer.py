# -*- coding: utf-8 -*-
"""TRL / peft 的参数组装与训练调用（本模块是唯一直接接触 trl / peft 的地方）。

RL_MODE=off 的进程不导入本模块。模块级导入只有标准库和 sro.rl.data
（sro.config 仅 TYPE_CHECKING），trl、peft 分别只在 train 和
build_lora_config 的函数体内导入，保证未装依赖的机器也能 import。
"""
from __future__ import annotations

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
    """从 GRPOConfig（或任何带同名字段的对象）取 ALGORITHM_KEYS 的字段。"""
    return {key: getattr(grpo_config, key) for key in ALGORITHM_KEYS}


def release_training_memory(trainer) -> None:
    """训练结束后释放显存，给随后的评测端点（vllm serve）腾出整卡。

    依次做三件事（调用方在调用之后不得再持有 trainer 的引用，本函数
    的 gc.collect() 才能回收训练对象图）：
    1. 显式停掉 TRL colocate 的 vLLM 引擎。TRL 1.19 没有公开的关闭
       API，只能沿 trainer.vllm_generation.llm.llm_engine.engine_core 取
       engine-core 客户端、调它公开的 shutdown()（vLLM 0.34 的
       MPClient.shutdown）；不停的话引擎子进程要等 GC 才退，显存一直
       被占，vllm serve（默认要 90% 显存）就起不来。全程 getattr 链
       防御：use_vllm 关闭时 trainer 上根本没有 vllm_generation。
    2. gc.collect()：回收 trainer / 优化器 / 模型对象图里的引用环。
    3. torch 可用时 synchronize + empty_cache，并打印一行剩余显存
       （GPU 机器上排查就看这一行）。torch 未安装（无 GPU 的开发机）
       时静默跳过。
    """
    import gc

    # 1. 停掉 colocated 的 vLLM engine-core（若有）
    engine_core = getattr(getattr(getattr(getattr(
        trainer, "vllm_generation", None), "llm", None),
        "llm_engine", None), "engine_core", None)
    shutdown = getattr(engine_core, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception as e:
            print(f"[WARN] failed to shut down the colocated vLLM engine: {e}")

    # 2. 回收训练对象图（引用环靠 gc，单引用计数靠调用方丢弃 trainer）
    gc.collect()

    # 3. 清空 CUDA 缓存并报告剩余显存；无 torch / 无 CUDA 时静默返回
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
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    print(f"[RL] GPU memory after training: "
          f"{free / (1 << 30):.2f} GiB free of {total / (1 << 30):.2f} GiB")


def train(model_path: str, rows: list[dict], reward_func,
          cfg: Config, *, seed: int, run_dir: str) -> TrainOutcome:
    """跑一次 LoRA GRPO 训练并保存 adapter，返回 TrainOutcome。

    trl 在函数体内导入。reward_func 是 make_correctness_reward 的返回值，
    TRL 会把数据集各列（gold / answer_type / dataset）按行对齐地传给它。

    训练与保存（成功或抛异常）结束后调 release_training_memory 释放显存
    （try/finally，失败也不留孤儿 engine-core 进程）。trainer 只活在
    _fit_and_save 的栈帧里：帧一结束引用即断，随后的流程不再碰到它。
    """
    # 空 rows 守卫放在 import trl 之前：空数据集不该付出加载重依赖的代价
    # （不拦的话 max([]) 会抛一条没人看得懂的 ValueError）
    if not rows:
        raise ValueError(
            "train: rows is empty; GRPO needs at least one training prompt "
            "(check the train split / quotas)")
    import trl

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

    # 3. 计时训练，把 adapter 存到 run_dir/adapter（PEFT 模型的
    #    save_model 只落 adapter 权重与配置，不落 base）。trainer 只活在
    #    _fit_and_save 的栈帧里，TrainOutcome 要的值在释放显存之前取尽
    #    （释放之后 trainer 不可再用），captured 带出来。
    adapter_dir = os.path.join(run_dir, "adapter")
    start = time.monotonic()
    captured: dict = {}

    def _fit_and_save() -> None:
        # 建 trainer：base 模型冻结，peft_config 注入 LoRA 只训 adapter
        trainer = trl.GRPOTrainer(
            model=model_path,
            reward_funcs=[reward_func],
            args=grpo_config,
            train_dataset=to_hf_dataset(rows),
            peft_config=build_lora_config(cfg),
        )
        try:
            trainer.train()
            trainer.save_model(adapter_dir)
            captured["seconds"] = time.monotonic() - start
            captured["steps"] = trainer.state.global_step
            captured["generation_batch_size"] = trainer.args.generation_batch_size
            captured["log_history"] = list(trainer.state.log_history)
            captured["algorithm"] = algorithm_record(trainer.args)
        finally:
            # 成功失败都释放显存：训练/保存抛异常也不留孤儿 engine-core
            release_training_memory(trainer)

    _fit_and_save()

    # 4. 汇总：rollouts = 步数 × 每批生成数；reward 取最后一条带 reward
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
