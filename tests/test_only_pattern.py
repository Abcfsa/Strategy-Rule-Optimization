# -*- coding: utf-8 -*-
"""--only-pattern-rerun（Phase 2c）的测试。

覆盖：训练前 prompt 还原（评测时 strategy 是训练前文本、跑完恢复进化后
文本）；链式逐模式；none 拒绝；落盘 val_only_pattern_<mode>.json 与
summary only_pattern_rerun / pattern_only_gain；CLI 覆盖进 config.json；
不给参数时输出与旧版一致。

    python tests/test_only_pattern.py

假客户端 + 假数据集，不触网、不用 GPU。
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from request_probe import FakeEmbedder, RecordingClient, pin_env
from sro import Strategy
from sro.llm import TrainSample

pin_env()
FAILS = []


def check(name, got, want):
    if got != want:
        FAILS.append(f"{name}: got {got!r}, want {want!r}")


import main as m
import sro.datasets as D
import sro.llm as L

L.Embedder = FakeEmbedder
L._get_task_client = lambda: RecordingClient()
tiny = [TrainSample(f"q{i}", "42", "numeric", "gsm8k") for i in range(4)]
saved_load = D.load
D.load = lambda dataset, **kw: (list(tiny), list(tiny), list(tiny))

# 记录 Phase 2c 评测时的策略文本与匹配模式
seen = []
saved_phase2 = m.run_phase2


def spy_phase2(engine, eval_set, dataset, eval_name, mode=None):
    seen.append((mode, engine.task_lm.strategy.text))
    return saved_phase2(engine, eval_set, dataset, eval_name, mode=mode)


# 假训练：把策略改成进化后文本（模拟 train_and_reflect 的效果）
saved_tar = m.SROEngine.train_and_reflect


def fake_tar(self, train_set, n_iters=3, candidates_per_iter=2, verbose=True,
             val_set=None):
    self.task_lm.strategy = Strategy(text="EVOLVED", version=1)
    return [{"iteration": 1, "strategy_version": 1}]


m.run_phase2 = spy_phase2
m.SROEngine.train_and_reflect = fake_tar
tmp = tempfile.mkdtemp()
try:
    # 链式：vector+llm，初始 prompt 显式给定
    out = os.path.join(tmp, "chain")
    m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, out, "classic", False,
                  initial_prompt="INITIAL", only_pattern_rerun="vector+llm")
    s = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
    c = json.load(open(os.path.join(out, "config.json"), encoding="utf-8"))
    # Phase 2 用进化后策略；Phase 2c 两段用训练前 INITIAL
    p2 = [x for x in seen if x[0] == "vector"]
    p2c = [x for x in seen if x[0] and x[0].startswith("only-pattern-")]
    check("phase2 evolved", p2[0][1], "EVOLVED")
    check("2c modes", [x[0] for x in p2c], ["only-pattern-vector", "only-pattern-llm"])
    check("2c restored prompt", [x[1] for x in p2c], ["INITIAL", "INITIAL"])
    check("summary block", set(s["only_pattern_rerun"]), {"vector", "llm"})
    check("gain block", set(s["pattern_only_gain"]), {"vector", "llm"})
    check("config records spec", c["only_pattern_rerun"], "vector+llm")
    check("detail files", sorted(f for f in os.listdir(out)
                                 if f.startswith("val_only_pattern_")),
          ["val_only_pattern_llm.json", "val_only_pattern_vector.json"])
    # gain = 2c − Phase 0（假客户端全对 → 都是 1.0，差 0）
    check("gain value", s["pattern_only_gain"]["vector"], 0.0)

    # none 拒绝
    try:
        m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, os.path.join(tmp, "bad"),
                      "classic", False, only_pattern_rerun="vector+none")
        raised = ""
    except ValueError as e:
        raised = str(e)
    check("none rejected", "none" in raised and "Phase 0" in raised, True)
    # CLI 覆盖会写回配置单例：清掉，避免污染后续"不给参数"用例
    m.get_config().only_pattern_rerun = ""

    # 不给参数：无新键、无新文件
    seen.clear()
    out2 = os.path.join(tmp, "off")
    m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, out2, "classic", False)
    s2 = json.load(open(os.path.join(out2, "summary.json"), encoding="utf-8"))
    check("off no block", "only_pattern_rerun" in s2, False)
    check("off no files", [f for f in os.listdir(out2)
                           if f.startswith("val_only_pattern")], [])
    check("off no 2c", [x for x in seen if x[0] and "only-pattern" in x[0]], [])
finally:
    m.run_phase2 = saved_phase2
    m.SROEngine.train_and_reflect = saved_tar
    D.load = saved_load

# CLI 解析
parser = m.build_parser(m.get_config())
a = parser.parse_args(["--only-pattern-rerun", "llm+random"])
check("cli parse", a.only_pattern_rerun, "llm+random")

# --minibatch-size / --max-prompt-length：解析 + 覆盖进引擎与 config.json
a2 = parser.parse_args(["--minibatch-size", "3", "--max-prompt-length", "100000"])
check("cli minibatch", a2.minibatch_size, 3)
check("cli maxprompt", a2.max_prompt_length, 100000)
D.load = lambda dataset, **kw: (list(tiny), list(tiny), list(tiny))
m.SROEngine.train_and_reflect = fake_tar
try:
    out3 = os.path.join(tmp, "flags")
    m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, out3, "classic", False,
                  minibatch_size=3, max_prompt_length=100000)
    c3 = json.load(open(os.path.join(out3, "config.json"), encoding="utf-8"))
    check("minibatch recorded", c3["minibatch_size"], 3)
    check("maxprompt recorded", c3["max_prompt_length"], 100000)
finally:
    m.SROEngine.train_and_reflect = saved_tar
    D.load = saved_load

if FAILS:
    print(f"only-pattern rerun: {len(FAILS)} FAILED")
    for f in FAILS:
        print("  " + f)
    sys.exit(1)
print("only-pattern rerun: OK (restore / chain / none-reject / artifacts / off-path)")
