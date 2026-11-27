# -*- coding: utf-8 -*-
"""RL 训练数据行：把 TrainSample 经 TaskLM.render_messages 渲染成 TRL 数据行。

RL 训练与 SRO 评测走同一条提示渲染代码（TaskLM.render_messages），
保证两边发出的请求一致。行序与输入样本序一致，gold / answer_type /
dataset 三个列与 prompt 同源于同一个 TrainSample，供奖励函数按行对齐。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # 仅注解用，运行时不导入（3.9 + future annotations）
    from sro.llm import TaskLM, TrainSample


def render_train_rows(train: list[TrainSample], task_lm: TaskLM) -> list[dict]:
    """把训练样本渲染成 TRL 数据行，行序与 train 一致。

    每行四个键、顺序固定：prompt（render_messages 的返回值）、gold、
    answer_type、dataset——四者来自同一个 TrainSample。
    """
    rows = []
    for sample in train:
        rows.append({
            "prompt": task_lm.render_messages(sample.problem, None, sample.dataset),
            "gold": sample.answer,
            "answer_type": sample.answer_type,
            "dataset": sample.dataset,
        })
    return rows


def to_hf_dataset(rows: list[dict]) -> "datasets.Dataset":
    """把数据行转成 datasets.Dataset（datasets 只在函数体内导入）。"""
    import datasets

    return datasets.Dataset.from_list(rows)


def prompt_token_counts(model_path: str, rows: list[dict]) -> list[int]:
    """按 TRL 的渲染方式统计每行 prompt 的 token 数。

    渲染与 TRL 相同：apply_chat_template 开 add_generation_prompt、关
    thinking，取 input_ids[0] 的长度。tokenizer 只在函数体内导入。
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    counts = []
    for row in rows:
        out = tokenizer.apply_chat_template(
            conversation=[row["prompt"]],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            enable_thinking=False,
        )
        counts.append(len(out["input_ids"][0]))
    return counts
