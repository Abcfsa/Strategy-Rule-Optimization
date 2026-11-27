# -*- coding: utf-8 -*-
"""TaskLM 请求基准回归测试（任务 1 Step 4）。

capture() 在当前代码上重跑全部基准用例，与改代码前采集的
tests/fixtures/tasklm_requests.json 逐条比对：请求序列或结果有任何
偏差都会让本测试失败——RL 模式的改动不得破坏 RL_MODE=off 的行为。
"""
from __future__ import annotations

import io, json, os, sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from request_probe import capture, pin_env

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "fixtures", "tasklm_requests.json")

pin_env()
now = capture()
with open(FIXTURE, encoding="utf-8") as f:
    base = json.load(f)
assert [c["name"] for c in now] == [c["name"] for c in base]
for a, b in zip(now, base):
    assert json.dumps(a, sort_keys=True, ensure_ascii=False) \
        == json.dumps(b, sort_keys=True, ensure_ascii=False), a["name"]
print(f"tasklm request baseline: {len(now)} cases identical")
