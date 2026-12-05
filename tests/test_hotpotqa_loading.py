# -*- coding: utf-8 -*-
"""HotpotQA 加载诊断：问题/答案/参考文档到底进了 prompt 没有。

背景：正确率 ~25–30% 远低于官方 distractor 设置的 60–70%。怀疑
loader 只取 question/answer、丢掉了原生 context（10 段参考文档），
模型实际在闭卷作答。本测试用真实数据文件 + 假客户端逐层验证：

  1. 原始数据每条含 context / supporting_facts；
  2. loader 产出的 TrainSample.problem 是否含文档内容；
  3. TaskLM.render_messages 发出的 user/system 是否含文档内容；
  4. 格式指令是否声称 "based on the context"（与输入矛盾）；
  5. 量化：dev 切片里多少题的答案字符串只出现在 context 中
     （闭卷不可答的下界估计），多少题是 yes/no。

    python tests/test_hotpotqa_loading.py

不触网、不用 GPU；需要 ../HotpotQA/raw 数据文件在位。
"""
from __future__ import annotations

import io
import json
import random
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from request_probe import RecordingClient, build_engine, pin_env

pin_env()

RAW = "../HotpotQA/raw/hotpot_dev_distractor_v1.json"
data = json.load(open(RAW, encoding="utf-8"))
print(f"raw dev items: {len(data)}")

# ---- 1. 原始数据结构 ----
item = data[0]
assert "context" in item and "supporting_facts" in item
assert len(item["context"]) == 10
print("1. raw item fields:", sorted(item))
print("   context paragraphs:", len(item["context"]),
      "| supporting_facts:", item["supporting_facts"][:2])

# ---- 2. loader 是否带上 context ----
from sro.datasets import load

train, val, test = load("hotpotqa", n_train=10, n_val=10, n_test=300, seed=42)
# 用题面把 TrainSample 对回原始条目（problem 现在含 context，取 Question: 行）
by_q = {x["question"]: x for x in data}


def question_of(problem: str) -> str:
    if problem.startswith("Context:"):
        return problem.rsplit("Question: ", 1)[-1]
    return problem


matched = [(s, by_q[question_of(s.problem)]) for s in test
           if question_of(s.problem) in by_q]
assert len(matched) == len(test), "test 题面应能精确对回原始数据"
# 空串/极短句（如 "Good Bye Lenin!"）会假阳性：只数 ≥40 字符的句子
with_ctx = sum(1 for s, raw in matched
               if any(len(sent) >= 40 and sent in s.problem
                      for _, sents in raw["context"] for sent in sents))
print(f"2. loader: {len(test)} test samples; problem 含 context 句子的: {with_ctx}")
print("   problem 示例:", repr(test[0].problem[:100]))
print("   problem 长度中位数:", sorted(len(s.problem) for s in test)[len(test)//2], "字符")
print("   （原始 context 全文长度中位数:",
      sorted(sum(len(t) + sum(map(len, ss)) for t, ss in r["context"])
             for _, r in matched)[len(matched)//2], "字符）")

# ---- 3. 实际发出的 prompt ----
rec = RecordingClient()
eng = build_engine("hotpotqa", client=rec)
sample = test[0]
msgs = eng.task_lm.render_messages(sample.problem, None, sample.dataset)
raw0 = by_q[question_of(sample.problem)]
ctx_sentences = [sent for _, sents in raw0["context"] for sent in sents if len(sent) >= 40]
user_has_ctx = any(sent in msgs[1]["content"] for sent in ctx_sentences)
sys_has_ctx = any(sent in msgs[0]["content"] for sent in ctx_sentences)
print(f"3. prompt: user 含 context 句子: {user_has_ctx} | system 含: {sys_has_ctx}")
print("   user 全文:", repr(msgs[1]["content"][:120]))

# ---- 4. 格式指令与输入是否矛盾 ----
fmt = msgs[0]["content"]
claims_context = "based on the context" in fmt
print(f"4. 格式指令声称 'based on the context': {claims_context}，"
      f"而输入含 context: {user_has_ctx or sys_has_ctx}")

# ---- 5. 量化闭卷不可答的程度 ----
yesno = sum(1 for _, r in matched if r["answer"].lower() in ("yes", "no"))
# 答案字符串（小写）出现在 context 里、但题目本身不含 → 答案依据在文档中
answer_in_ctx_only = 0
for s, r in matched:
    a = r["answer"].lower()
    if a in ("yes", "no"):
        continue
    in_ctx = any(a in sent.lower() for _, sents in r["context"] for sent in sents)
    in_q = a in question_of(s.problem).lower()
    if in_ctx and not in_q:
        answer_in_ctx_only += 1
print(f"5. 300 题切片: yes/no 题 {yesno}；答案只出现在 context（题面不含）的 {answer_in_ctx_only}")
print(f"   → 至少 {answer_in_ctx_only}/300 题的答案依据在给定文档里，闭卷设置天然吃亏")

# ---- 结论 ----
print()
if user_has_ctx and with_ctx == len(test):
    print("结论：context 已进入全部样本的 prompt（distractor 阅读理解设置），")
    print("      与格式指令 'based on the context' 一致。")
elif not user_has_ctx and not sys_has_ctx:
    print("结论：loader 丢弃了 context，模型闭卷作答（26.12.05 前的旧行为）。")
else:
    print(f"结论：部分样本含 context（{with_ctx}/{len(test)}），需检查。")
