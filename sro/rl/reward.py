# -*- coding: utf-8 -*-
"""TRL 奖励函数：把 TaskLM.judge_output 包成 GRPO 的 correctness reward。

RL 训练与 SRO 评测走同一条判分代码（TaskLM.judge_output），本模块只
负责补齐 TRL 的函数签名约定（数据集各列经 kwargs 以列表传入、按行与
completions 对齐）和 rollout 日志。
"""
from __future__ import annotations

import json
from typing import Callable, Optional


def completion_text(completion) -> str:
    """从 TRL 的 completion 形态里取出纯文本。

    支持三种形态：字符串；[{"role": "assistant", "content": str}]；
    以及 content 为 [{"type": "text", "text": ...}] 列表（TRL 1.19 的
    多段 content 形态），多段文本直接拼接。
    """
    if isinstance(completion, str):
        return completion
    parts = []
    for message in completion:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part.get("text") or "")
    return "".join(parts)


def make_correctness_reward(judge: Callable,
                            log_path: Optional[str] = None) -> Callable:
    """把 judge（签名同 TaskLM.judge_output）包成 TRL 奖励函数。

    返回名为 sro_correctness 的普通命名函数（TRL 按函数名派生指标名），
    签名 sro_correctness(prompts, completions, completion_ids, **kwargs)
    -> list[float]，答对 1.0、答错 0.0。TRL 把数据集的每一列都作为同名
    kwarg 的列表传入，gold / answer_type / dataset 三列按行与 completions
    对齐；可选的 trainer_state 提供 global_step，没有时记 None。
    log_path 非 None 时每判一条往该文件追加一行 JSON rollout 日志
    （UTF-8，append 模式）。
    """

    def sro_correctness(prompts, completions, completion_ids,
                        **kwargs) -> list[float]:
        golds = kwargs["gold"]
        answer_types = kwargs["answer_type"]
        dataset_names = kwargs["dataset"]
        trainer_state = kwargs.get("trainer_state")
        step = (trainer_state.global_step
                if trainer_state is not None else None)
        rewards = []
        for i, completion in enumerate(completions):
            text = completion_text(completion)
            answer, correct = judge(text, golds[i],
                                    answer_type=answer_types[i],
                                    sample_dataset=dataset_names[i])
            reward = 1.0 if correct else 0.0
            if log_path:
                record = {
                    "step": step,
                    "system": prompts[i][0]["content"],
                    "user": prompts[i][1]["content"],
                    "completion": text,
                    "gold": golds[i],
                    "answer": answer,
                    "correct": bool(correct),
                    "reward": reward,
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            rewards.append(reward)
        return rewards

    return sro_correctness
