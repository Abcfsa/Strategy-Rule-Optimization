# -*- coding: utf-8 -*-
"""rl_only 模式的编排：设起始策略 → RL 阶段 → 单端点四轮评测 → 汇总。

RL 训练结束后只起一个 vllm serve：同一份基座权重以 BASE_MODEL_NAME、
加 LoRA 适配器后以 LORA_MODEL_NAME 两个名字对外服务。基座权重训练中
不变，训练后评它等价于训练前评它，因此 Phase 0 基线放在训练之后、
同一端点上跑，省掉一次起停。

评测期间临时替换 task_lm 的 client 与 model（Phase 0 用基座名，其余
三轮用 LoRA 名），并按全局约束把 enable_thinking 关成 False、
thinking_budget 关成 0（RL 模式的评测一律不思考，与训练侧同口径），
finally 里一并恢复；空策略对照由 run_eval_with_empty_strategy 单独
负责策略文本的保存与恢复。采样口径按 TaskLM.n_calls 的段前后差值
统计（全局约束）。

phase_fn / endpoint_factory 默认取模块级名字（run_rl_phase /
VllmEndpoint），且在函数体内解析——测试替换本模块的同名属性即可生效。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

from sro import Strategy
from sro.engine import _default_prompt

from .phase import RLPhaseResult, run_rl_phase
from .serving import (BASE_MODEL_NAME, LORA_MODEL_NAME, ServeSpec, VllmEndpoint,
                      fit_gpu_memory_utilization, gpu_free_memory)

if TYPE_CHECKING:  # 仅注解用，运行时不导入
    from sro.config import Config
    from sro.llm import TrainSample


def starting_strategy_text(engine, evo_mode: str) -> str:
    """rl_only 的起始策略文本。

    显式给过 initial_prompt（含空串）就原样用；否则 gepa / npo 沿用
    它们在 SRO 里的通用兜底 _default_prompt()，classic 从空策略起步
    （与 classic 模式自身的行为一致）。
    """
    if engine.initial_prompt is not None:
        return engine.initial_prompt
    if evo_mode in ("gepa", "npo"):
        return _default_prompt()
    return ""


def run_eval_with_empty_strategy(engine, eval_set: list[TrainSample]) -> list[dict]:
    """空策略对照：临时清空策略文本，单遍评测后恢复。

    衡量"LoRA 权重自身的水平"——不带任何策略提示，与 strategy_only
    （带策略的单遍）之差即 RL 训练与策略叠加前后的策略净贡献。评测抛
    异常也保证策略文本恢复。
    """
    task_lm = engine.task_lm
    saved_text = task_lm.strategy.text
    task_lm.strategy.text = ""
    try:
        return engine.run_eval_no_patterns(eval_set, label="RL empty-strategy")
    finally:
        task_lm.strategy.text = saved_text


@dataclass
class RLOnlyResult:
    """一次 rl_only 流程的结果，main 据此写 summary 的 rl 块。"""

    phase: RLPhaseResult                    # RL 阶段（训练）的结果
    initial_baseline: Optional[list[dict]]  # Phase 0：基座权重 + 起始策略；跳过时为 None
    standard: list[dict]                    # Phase 2 标准流程（LoRA 权重）
    strategy_only: list[dict]               # 单遍、带策略（LoRA 权重）
    empty_strategy: list[dict]              # 单遍、空策略（LoRA 权重）
    samples: dict[str, int]                 # 各段评测的 n_calls 差值（sro 段仅 sro_then_rl 非零）
    served_names: dict[str, str]            # 端点上基座 / LoRA 的模型名
    n_train_pool: int                       # 训练池题数（len(train)，进 budget.train_pool）
    mode: str = "rl_only"                   # rl_only / sro_then_rl
    sro_history: Optional[list[dict]] = None  # sro_then_rl 的 SRO 迭代历史（rl_only 为 None）


def run_rl_only(engine, train: list[TrainSample], eval_set: list[TrainSample], *,
                dataset: str, eval_name: str, cfg: Config, seed: int, run_dir: str,
                skip_initial_baseline: bool, run_phase2: Callable,
                phase_fn: Optional[Callable] = None,
                endpoint_factory: Optional[Callable] = None,
                sro_first: bool = False, n_iters: int = 3,
                val_set: Optional[list[TrainSample]] = None,
                sro_train_fn: Optional[Callable] = None) -> RLOnlyResult:
    """编排一次 rl_only / sro_then_rl 流程并返回 RLOnlyResult。

    顺序固定：validate_rl → [sro_first 时先跑 SRO 进化（train_and_reflect），
    保留进化出的策略] → 设起始策略（rl_only 用兜底；sro_then_rl 用进化后
    的策略文本）→ RL 阶段（phase_fn，训练）→ 起一个端点（基座 + LoRA
    两个名字）→ Phase 0 基线（基座名，可跳过）→ Phase 2 标准流程
    （run_phase2，LoRA 名）→ 单遍带策略 → 单遍空策略 → 停端点。
    client 与 model 在 finally 里恢复，评测抛异常也不留下被替换的状态。

    sro_first=True 即 M2 的 sro_then_rl：SRO 阶段走 engine 当前的
    task/reflection 客户端（HTTP 或进程内引擎，由 is_vllm 开关决定），
    RL 阶段照常 colocate；SRO 采样数记进 samples["sro"]（n_calls 差值）。
    sro_train_fn 可注入（测试用假 SRO 训练），None 时用
    engine.train_and_reflect(train, n_iters, val_set=val_set)。

    run_phase2 由调用方（main）传入：run_phase2(engine, eval_set,
    dataset, eval_name) -> (结果列表, 正确数)，复用 RL_MODE=off 的
    Phase 2 流程。
    """
    # 默认值在调用时按模块级名字解析：测试替换 sro.rl.pipeline.run_rl_phase /
    # sro.rl.pipeline.VllmEndpoint 后，不传这两个参数即可生效
    if phase_fn is None:
        phase_fn = run_rl_phase
    if endpoint_factory is None:
        endpoint_factory = VllmEndpoint

    cfg.validate_rl()

    samples: dict[str, int] = {"sro": 0}
    sro_history: Optional[list[dict]] = None   # rl_only 没有 SRO 段，保持 None
    if sro_first:
        # 0. SRO 进化阶段（M2 sro_then_rl）：照常 train_and_reflect，
        #    进化出的策略文本留给 RL 采样与后续评测共用
        if sro_train_fn is None:
            sro_train_fn = engine.train_and_reflect
        before = engine.task_lm.n_calls
        sro_history = sro_train_fn(train, n_iters=n_iters, val_set=val_set)
        samples["sro"] = engine.task_lm.n_calls - before
        evolved_text = engine.task_lm.strategy.text
        engine.task_lm.strategy = Strategy(text=evolved_text, version=0)
    else:
        # 1. 起始策略：RL 采样与后续评测共用这一份策略文本
        engine.task_lm.strategy = Strategy(
            text=starting_strategy_text(engine, engine.evo_mode), version=0)

    # 2. RL 阶段（训练），产出 adapter
    phase = phase_fn(engine, train, cfg, dataset=dataset, seed=seed, run_dir=run_dir)

    # 3. 单端点：同一份基座权重挂 LoRA 适配器，两个名字对外服务。
    #    显存占比是上限（RL_EVAL_GPU_MEM_UTIL）：vLLM 启动时就要求"空闲显存
    #    >= 占比 × 总显存"，同一张卡上还有别的进程（或本进程没放干净的显存）
    #    时按当时的空闲显存收缩，否则训练跑完了服务器才起不来
    free_bytes, total_bytes = gpu_free_memory()
    utilization = fit_gpu_memory_utilization(cfg.rl_eval_gpu_mem_util, free_bytes, total_bytes)
    if utilization != cfg.rl_eval_gpu_mem_util:
        print(f"[RL] GPU memory before evaluation: {free_bytes / (1 << 30):.2f} GiB free of "
              f"{total_bytes / (1 << 30):.2f} GiB; vllm serve asks for "
              f"{utilization:g} of it instead of {cfg.rl_eval_gpu_mem_util:g} "
              f"(--rl-eval-gpu-mem-util)")
    spec = ServeSpec(model_path=cfg.rl_model_path, port=cfg.rl_port,
                     adapter_dir=phase.adapter_dir, lora_rank=cfg.rl_lora_rank,
                     gpu_memory_utilization=utilization)
    initial_baseline: Optional[list[dict]] = None
    standard: Optional[list[dict]] = None
    strategy_only: Optional[list[dict]] = None
    empty_strategy: Optional[list[dict]] = None
    with endpoint_factory(spec, os.path.join(run_dir, "vllm_serve.log")) as ep:
        task_lm = engine.task_lm
        saved_client, saved_model = task_lm.client, task_lm.model
        saved_thinking = (task_lm.enable_thinking, task_lm.thinking_budget)
        task_lm.client = ep.make_client()
        # RL 模式的评测一律关思考（全局约束，与训练侧的
        # enable_thinking=False 同口径），不受 .env 的
        # TASK_ENABLE_THINKING / TASK_THINKING_BUDGET 影响
        task_lm.enable_thinking = False
        task_lm.thinking_budget = 0
        try:
            # Phase 0：基座权重 + 起始策略（基座不可变，训练后评 == 训练前评）
            if not skip_initial_baseline:
                task_lm.model = BASE_MODEL_NAME
                before = task_lm.n_calls
                initial_baseline = engine.run_initial_baseline(eval_set)
                samples["initial_baseline"] = task_lm.n_calls - before
            else:
                samples["initial_baseline"] = 0

            # Phase 2 标准流程：LoRA 权重 + 起始策略（run_phase2 里自管 KB/检索）
            task_lm.model = LORA_MODEL_NAME
            before = task_lm.n_calls
            standard, _ = run_phase2(engine, eval_set, dataset, eval_name)
            samples["standard"] = task_lm.n_calls - before

            # 单遍、带策略：隔离 Phase 2 里 KB 注入的净贡献
            before = task_lm.n_calls
            strategy_only = engine.run_eval_no_patterns(eval_set, label="RL strategy-only")
            samples["strategy_only"] = task_lm.n_calls - before

            # 单遍、空策略：LoRA 权重自身的水平（策略文本在 finally 里恢复）
            before = task_lm.n_calls
            empty_strategy = run_eval_with_empty_strategy(engine, eval_set)
            samples["empty_strategy"] = task_lm.n_calls - before
        finally:
            task_lm.client = saved_client
            task_lm.model = saved_model
            task_lm.enable_thinking, task_lm.thinking_budget = saved_thinking

    return RLOnlyResult(
        phase=phase,
        initial_baseline=initial_baseline,
        standard=standard,
        strategy_only=strategy_only,
        empty_strategy=empty_strategy,
        samples=samples,
        served_names={"base": BASE_MODEL_NAME, "rl": LORA_MODEL_NAME},
        n_train_pool=len(train),
        mode="sro_then_rl" if sro_first else "rl_only",
        sro_history=sro_history,
    )


def rl_summary_block(result: RLOnlyResult, cfg: Config) -> dict:
    """把 RLOnlyResult 汇总成 summary.json 的 rl 块。

    accuracy 四个键与四轮评测一一对应；对应列表为 None（被跳过）或
    空列表时记 None，不造 0 分。
    """

    def _accuracy(rows: Optional[list[dict]]) -> Optional[float]:
        if not rows:
            return None
        return sum(1 for r in rows if r["correct"]) / len(rows)

    phase = result.phase
    block = {
        "mode": result.mode,
        "model_path": cfg.rl_model_path,
        "served_names": dict(result.served_names),
        "algorithm": phase.algorithm,
        "budget": {
            "steps": phase.steps,
            "prompts_per_step": cfg.rl_prompts_per_step,
            "group_size": cfg.rl_group_size,
            "rollouts": phase.rollouts,
            "train_pool": result.n_train_pool,
        },
        "samples": result.samples,
        "adapter_dir": phase.adapter_dir,
        "final_reward": phase.final_reward,
        "gpu_seconds": phase.seconds,
        "accuracy": {
            "initial": _accuracy(result.initial_baseline),
            "standard": _accuracy(result.standard),
            "strategy_only": _accuracy(result.strategy_only),
            "empty_strategy": _accuracy(result.empty_strategy),
        },
    }
    if result.sro_history is not None:
        block["sro_iterations"] = result.sro_history
    return block
