# -*- coding: utf-8 -*-
"""匹配模式链（TEST_MATCH_METHOD / --test-match-method）的测试。

覆盖：parse_match_methods 的解析与报错；none 模式不注入 pattern 且关
动态学习；链式评测逐模式切换、每段重置 random RNG、none 段临时关动态
学习后恢复；落盘的 match_modes / val_results_<mode>.json /
val_no_pattern.json / pattern_injection_gain。

    python tests/test_match_modes.py

纯本地：FakeEmbedder + RecordingClient，不触网、不用 GPU。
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

from request_probe import FakeEmbedder, RecordingClient, build_engine, pin_env
from sro.engine import SROEngine, parse_match_methods
from sro.llm import Example, TrainSample

pin_env()
FAILS: list[str] = []


def check(name, got, want):
    if got != want:
        FAILS.append(f"{name}: got {got!r}, want {want!r}")


def raises(name, fn, frag):
    try:
        fn()
    except ValueError as e:
        if frag not in str(e):
            FAILS.append(f"{name}: error message lacks {frag!r}: {e}")
        return
    FAILS.append(f"{name}: no ValueError raised")


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
check("single", parse_match_methods("llm"), ["llm"])
check("chain", parse_match_methods("llm+random+none"), ["llm", "random", "none"])
check("case/space", parse_match_methods(" LLM + Random "), ["llm", "random"])
raises("unknown", lambda: parse_match_methods("llm+bogus"), "unknown mode")
raises("empty segment", lambda: parse_match_methods("llm++none"), "empty segment")
raises("empty", lambda: parse_match_methods(""), "empty segment")
raises("duplicate", lambda: parse_match_methods("llm+llm"), "duplicate")

eng = build_engine("gsm8k")
check("engine default chain", eng.test_match_methods, ["vector"])
check("engine current", eng.test_match_method, "vector")
eng2 = SROEngine(embedder=FakeEmbedder(), test_match_method="llm+random+none")
check("engine chain", eng2.test_match_methods, ["llm", "random", "none"])
check("engine first", eng2.test_match_method, "llm")
raises("engine bad", lambda: SROEngine(embedder=FakeEmbedder(), test_match_method="nope"),
       "unknown mode")

# ---------------------------------------------------------------------------
# none 模式：不注入 pattern、不触发动态学习
# ---------------------------------------------------------------------------
rec = RecordingClient()
eng3 = build_engine("gsm8k", client=rec)
eng3.kb.add_pattern(Example(text="Always double-check arithmetic."))
eng3.dynamic_learning = True
eng3.test_match_method = "none"
sample = TrainSample("2+2?", "4", "numeric", "gsm8k")
answer, meta = eng3.inference(sample.problem, sample=sample)
check("none branch", meta["branch"], "miss")
check("none no injection", meta["matched_examples"], [])
check("none no dynamic", meta["dynamic_added"], False)
check("none no pattern in prompt",
      any("double-check arithmetic" in r["system"] for r in rec.requests), False)

# vector 模式对照：同 KB 能命中并注入
rec2 = RecordingClient()
eng4 = build_engine("gsm8k", client=rec2)
eng4.kb.add_pattern(Example(text="Always double-check arithmetic."))
eng4.dynamic_learning = False
eng4.match_threshold = -1.0     # 伪向量下保证命中
answer, meta = eng4.inference(sample.problem, sample=sample)
check("vector branch", meta["branch"], "match")
check("vector injection",
      any("double-check arithmetic" in r["system"] for r in rec2.requests), True)

# ---------------------------------------------------------------------------
# 链式评测（run_dataset 的 off 路径）：逐模式、RNG 重置、none 关动态学习
# ---------------------------------------------------------------------------
import main as m
import sro.datasets as D
import sro.llm as L

L.Embedder = FakeEmbedder
L._get_task_client = lambda: RecordingClient()
tiny = [TrainSample(f"q{i}", "42", "numeric", "gsm8k") for i in range(4)]
saved_load = D.load
D.load = lambda dataset, **kw: (list(tiny), list(tiny), list(tiny))

seen_modes = []
saved_phase2 = m.run_phase2


def spy_phase2(engine, eval_set, dataset, eval_name, mode=None):
    # 记录每段开始时的引擎状态；RNG 每段都应是刚重置的（第一个 sample 一致）
    first_draw = engine._random_match_rng.random()
    seen_modes.append((mode, engine.test_match_method, engine.dynamic_learning,
                       round(first_draw, 10)))
    return saved_phase2(engine, eval_set, dataset, eval_name, mode=mode)


m.run_phase2 = spy_phase2
tmp_chain = tempfile.mkdtemp()
try:
    out = os.path.join(tmp_chain, "chain")
    m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, out, "classic", False,
                  test_match_method="random+none")
    s = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
    c = json.load(open(os.path.join(out, "config.json"), encoding="utf-8"))
finally:
    m.run_phase2 = saved_phase2

check("chain segments", [x[0] for x in seen_modes], ["random", "none"])
check("chain engine mode", [x[1] for x in seen_modes], ["random", "none"])
check("chain dyn per segment", [x[2] for x in seen_modes], [False, False])
check("rng reset per segment", seen_modes[0][3], seen_modes[1][3])
check("config chain string", c["test_match_method"], "random+none")
check("removed keys gone",
      ("test_use_patterns" in c or "test_no_pattern_rerun" in c), False)
check("match_modes block", set(s.get("match_modes", {})), {"random", "none"})
check("val_results = first mode",
      json.load(open(os.path.join(out, "val_results.json"), encoding="utf-8")),
      json.load(open(os.path.join(out, "val_results_random.json"), encoding="utf-8")))
check("none detail file", os.path.isfile(os.path.join(out, "val_results_none.json")), True)
check("val_no_pattern = none rows",
      json.load(open(os.path.join(out, "val_no_pattern.json"), encoding="utf-8")),
      json.load(open(os.path.join(out, "val_results_none.json"), encoding="utf-8")))
check("no_pattern_rerun block", s["no_pattern_rerun"]["total"], 4)
check("gain computed", s["pattern_injection_gain"],
      s["match_modes"]["random"]["accuracy"] - s["match_modes"]["none"]["accuracy"])

# 单模式：不写 match_modes / 逐模式明细，结构与旧版一致
try:
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "single")
        m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, out, "classic", False)
        s = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
        check("single no match_modes", "match_modes" in s, False)
        check("single no mode files",
              [f for f in os.listdir(out) if f.startswith("val_results_")], [])
        check("single no rerun", s["no_pattern_rerun"], None)
finally:
    D.load = saved_load

# ---------------------------------------------------------------------------
# --max-metric-calls：CLI 覆盖进引擎与 run_params
# ---------------------------------------------------------------------------
import sro.llm as L2
L2.Embedder = FakeEmbedder
L2._get_task_client = lambda: RecordingClient()
D.load = lambda dataset, **kw: (list(tiny), list(tiny), list(tiny))
try:
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "budget")
        m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, out, "classic", False,
                      max_metric_calls=77)
        c = json.load(open(os.path.join(out, "config.json"), encoding="utf-8"))
        check("budget override recorded", c["max_metric_calls"], 77)
        out2 = os.path.join(tmp, "budget_default")
        m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, out2, "classic", False)
        c2 = json.load(open(os.path.join(out2, "config.json"), encoding="utf-8"))
        from sro.config import get_config
        check("budget default recorded", c2["max_metric_calls"],
              get_config().max_metric_calls)
finally:
    D.load = saved_load

# CLI 解析：--max-metric-calls 与 --sro-vllm-quantization
import main as m2
from sro.config import get_config as gc2
parser = m2.build_parser(gc2())
a = parser.parse_args(["--max-metric-calls", "77",
                       "--sro-vllm-quantization", "bitsandbytes"])
check("cli budget", a.max_metric_calls, 77)
check("cli quant", a.sro_vllm_quantization, "bitsandbytes")
cfg_s = gc2()
saved_q = cfg_s.sro_vllm_quantization
m2._apply_rl_overrides(cfg_s, a)
check("quant into singleton", cfg_s.sro_vllm_quantization, "bitsandbytes")
cfg_s.sro_vllm_quantization = saved_q

# ---------------------------------------------------------------------------
if FAILS:
    print(f"match modes: {len(FAILS)} FAILED")
    for f in FAILS:
        print("  " + f)
    sys.exit(1)
print("match modes: OK (parse / none semantics / chain eval / artifacts)")
