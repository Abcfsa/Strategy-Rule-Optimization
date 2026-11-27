# -*- coding: utf-8 -*-
"""一个 RL 阶段：渲染训练数据、组装奖励函数、调用训练器并落盘产物。

本模块是 pipeline（调用方）执行单个 RL 阶段的入口。模块级导入只有标准
库与 sro.rl.data / sro.rl.reward；真实训练器 sro.rl.trainer.train 只在
train_fn 为 None 时在函数体内导入，保证 import 本模块不带入 trl / peft
等重依赖。不改 engine.task_lm.strategy：起始提示由调用方先设好。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Callable, Optional

from sro.rl.data import render_train_rows
from sro.rl.reward import make_correctness_reward

if TYPE_CHECKING:  # 仅注解用，运行时不导入
    from sro.config import Config
    from sro.llm import TrainSample


@dataclass
class RLPhaseResult:
    """一个 RL 阶段的结果，pipeline 据此写 summary 并落盘。

    由 trainer.TrainOutcome 转换而来：去掉 max_prompt_tokens、加上 run_dir。
    """
    adapter_dir: str
    steps: int
    rollouts: int
    final_reward: Optional[float]
    seconds: float
    algorithm: dict
    log_history: list[dict]
    run_dir: str


def run_rl_phase(engine, train: list[TrainSample], cfg: Config, *,
                 dataset: str, seed: int, run_dir: str,
                 train_fn: Optional[Callable] = None) -> RLPhaseResult:
    """跑一个 RL 阶段并持久化它产出的全部内容。

    步骤：建 run_dir -> 渲染训练数据行并写入 prompts.jsonl -> 组装奖励
    函数（rollout 日志写 run_dir/rollouts.jsonl）-> 调 train_fn（签名同
    trainer.train；None 时取真实训练器）-> 把 TrainOutcome 转成
    RLPhaseResult -> 落盘 rl_phase.json（除 log_history 外的全部字段）与
    trl_log_history.json（仅 log_history）。

    dataset 只作调用方的记账信息传入（每行的数据集标签来自样本本身），
    函数体不使用。engine.task_lm.strategy 不在这里改动。

    训练池为空直接抛 ValueError；池子小于 RL_PROMPTS_PER_STEP 时打一行
    [WARN]（GRPO 的 generation batch 靠重复采样补齐，同一道题会在一步
    里出现多次，组内优势照样可比，但用户应当知情）。
    """
    if not train:
        raise ValueError(
            "run_rl_phase: train is empty; an RL phase needs at least one "
            "training sample (check the train split / quotas)")
    if len(train) < cfg.rl_prompts_per_step:
        print(f"[WARN] train pool ({len(train)}) is smaller than "
              f"RL_PROMPTS_PER_STEP ({cfg.rl_prompts_per_step}); the same "
              "prompt will appear more than once in a generation batch")
    if train_fn is None:
        # 真实训练器在函数体内导入（重依赖不进模块级）；绑定到别名，
        # 避免遮蔽同名参数 train。
        from .trainer import train as _train
        train_fn = _train

    # 1. run_dir 先建好：奖励函数往 run_dir/rollouts.jsonl 追加日志，
    #    train_fn 也可能在里面建子目录
    os.makedirs(run_dir, exist_ok=True)

    # 2. 渲染训练数据行（行序与 train 一致，与 SRO 评测同一渲染代码）
    rows = render_train_rows(train, engine.task_lm)

    # 3. 数据行逐行写入 prompts.jsonl
    with open(os.path.join(run_dir, "prompts.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 4. 奖励函数：与 SRO 评测同一条判分代码（TaskLM.judge_output）
    reward_func = make_correctness_reward(
        engine.task_lm.judge_output,
        log_path=os.path.join(run_dir, "rollouts.jsonl"))

    # 5. 训练（train_fn 的签名与返回类型同 trainer.train）
    outcome = train_fn(cfg.rl_model_path, rows, reward_func, cfg,
                       seed=seed, run_dir=run_dir)

    # 6. TrainOutcome -> RLPhaseResult：去掉 max_prompt_tokens、加上 run_dir
    result = RLPhaseResult(
        adapter_dir=outcome.adapter_dir,
        steps=outcome.steps,
        rollouts=outcome.rollouts,
        final_reward=outcome.final_reward,
        seconds=outcome.seconds,
        algorithm=outcome.algorithm,
        log_history=outcome.log_history,
        run_dir=run_dir,
    )

    # 7. 落盘：rl_phase.json 存除 log_history 外的全部字段（按字段序），
    #    trl_log_history.json 单独存 log_history
    record = asdict(result)
    del record["log_history"]
    record["max_prompt_tokens"] = outcome.max_prompt_tokens
    with open(os.path.join(run_dir, "rl_phase.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    with open(os.path.join(run_dir, "trl_log_history.json"), "w", encoding="utf-8") as f:
        json.dump(result.log_history, f, ensure_ascii=False, indent=1)

    return result
