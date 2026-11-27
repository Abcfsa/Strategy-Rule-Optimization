# -*- coding: utf-8 -*-
"""TaskLM 四个新接口的测试（任务 2 Step 1）。

render_messages / judge_output / 可注入 client / n_calls 计数的直接行为
验证；RL_MODE=off 的请求级等价另由 test_tasklm_requests.py 对照
fixtures/tasklm_requests.json 把关。
"""
from __future__ import annotations

import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from request_probe import (CASE_BY_NAME, FakeEmbedder, RecordingClient,
                           build_engine, pin_env)
from sro.llm import TaskLM

pin_env()
eng = build_engine("gsm8k+math500", strategy="Be careful.")
lm = eng.task_lm
case = CASE_BY_NAME["mixed_math500"]
msgs = lm.render_messages(case["sample"].problem, case["context"], case["sample"].dataset)
expected = lm._assemble_system_prompt(
    "\n".join(e.to_prompt_str() for e in case["context"]), lm.dataset_formats["math500"])
assert msgs == [{"role": "system", "content": expected},
                {"role": "user", "content": case["sample"].problem}]
# 空标签回退到单数据集字段
assert lm.render_messages("Q") == [
    {"role": "system", "content": lm.dataset_format + "\n\n" + "Be careful."},
    {"role": "user", "content": "Q"}]

# judge_output
assert lm.judge_output("The answer is 42.", "42", None, "gsm8k") == ("42", True)
assert lm.judge_output("The answer is 41.", "42", None, "gsm8k") == ("41", False)
assert lm.judge_output("The answer is 42.", None, None, "gsm8k") == ("42", False)
seen = []
lm.dataset_judgers["fakeif"] = lambda raw, gold: seen.append(raw) or True
lm.dataset_answer_types["fakeif"] = "verifiable"
assert lm.judge_output("  full response  ", "x", None, "fakeif") == ("full response", True)
assert seen == ["  full response  "], "verifiable must judge the unstripped raw"

# client 注入与计数
rec = RecordingClient()
lm2 = TaskLM(embedder=FakeEmbedder(), client=rec)
n0 = lm2.n_calls
lm2.run("q", gold_answer="42", answer_type="numeric", sample_dataset="gsm8k")
lm2.mutate("fb", candidates=1)
assert lm2.n_calls - n0 == 1 and len(rec.requests) == 2
assert rec.requests[1]["system"].startswith("You are a prompt optimizer")
assert TaskLM(embedder=FakeEmbedder()).client is None
print("tasklm interface: OK")
