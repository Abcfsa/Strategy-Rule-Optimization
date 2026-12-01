# -*- coding: utf-8 -*-
"""M2 sro_then_rl 的编排测试（独立文件：test_rl_pipeline.py 在本机
392 行的 is_real 段就停，跑不到后面的段落）。

覆盖：SRO 段在最前且 val_set 原样传入；RL 采样与四轮评测全用进化出的
策略；samples.sro 记 n_calls 差值；summary 的 mode/sro_iterations；
rl_only 不受影响；SRO 训练抛异常不进 RL 段；main 的 --rl-mode
sro_then_rl 走 _run_rl_dataset 且 history.json 落 SRO 迭代历史。

    python tests/test_sro_then_rl.py

训练器与端点全用假件，不触网、不用 GPU。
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

from request_probe import RecordingClient, build_engine, pin_env
from sro import Strategy
from sro.config import Config
from sro.llm import TrainSample
from sro.rl.phase import RLPhaseResult
from sro.rl.pipeline import rl_summary_block, run_rl_only

pin_env()
GiB = 1 << 30
tmp = tempfile.mkdtemp()

import sro.rl.pipeline as P
P.gpu_free_memory = lambda: (78 * GiB, 80 * GiB)


def fresh(**over):
    c = Config.load()
    for k, v in over.items():
        setattr(c, k, v)
    return c


def phase_result(run_dir):
    return RLPhaseResult(adapter_dir="/r/adapter", steps=20, rollouts=1280,
                         final_reward=0.5, seconds=1.0,
                         algorithm={"loss_type": "dapo"}, log_history=[],
                         run_dir=run_dir)


events = []


class FakeEndpoint:
    def __init__(self, spec, log_path):
        self.spec = spec

    def __enter__(self):
        events.append(("serve",))
        return self

    def __exit__(self, *exc):
        events.append(("stop",))

    def make_client(self):
        return RecordingClient()


cfg = fresh(rl_model_path="/m/Qwen3-1.7B", rl_port=8123)
train = [TrainSample(f"t{i}", "42", "numeric", "gsm8k") for i in range(9)]
eval_set = [TrainSample(f"q{i}", a, "numeric", "gsm8k")
            for i, a in enumerate(("42", "42", "41"))]
val_set = [TrainSample(f"v{i}", "42", "numeric", "gsm8k") for i in range(2)]

eng = build_engine("gsm8k", strategy="")
eng.evo_mode = "gepa"


def fake_sro_train(train_set, n_iters=3, val_set=None):
    events.append(("sro", n_iters, len(train_set),
                   len(val_set) if val_set is not None else None))
    for _ in range(n_iters):
        eng.task_lm.run("warmup", gold_answer="42", sample_dataset="gsm8k")
    eng.task_lm.strategy = Strategy(text="EVOLVED-BY-SRO", version=n_iters)
    return [{"iteration": i + 1, "strategy_version": i + 1} for i in range(n_iters)]


def fake_phase(engine, tr, c, *, dataset, seed, run_dir):
    events.append(("phase", engine.task_lm.strategy.text))
    return phase_result(run_dir)


def run_once(es):
    out = [{"correct": eng.task_lm.run(s.problem, gold_answer=s.answer,
                                       sample_dataset=s.dataset).result.correct} for s in es]
    events.append(("eval", eng.task_lm.model, eng.task_lm.strategy.text))
    return out


eng.run_initial_baseline = lambda es: run_once(es)
eng.run_eval_no_patterns = lambda es, label="Phase 2b": run_once(es)


def fake_phase2(engine, es, dataset, eval_name):
    out = run_once(es)
    return out, sum(r["correct"] for r in out)


res = run_rl_only(eng, train, eval_set, dataset="gsm8k", eval_name="test",
                  cfg=cfg, seed=7, run_dir=os.path.join(tmp, "sro_rl"),
                  skip_initial_baseline=False, run_phase2=fake_phase2,
                  phase_fn=fake_phase, endpoint_factory=FakeEndpoint,
                  sro_first=True, n_iters=2, val_set=val_set,
                  sro_train_fn=fake_sro_train)
assert events[0] == ("sro", 2, 9, 2), events[0]
assert events[1] == ("phase", "EVOLVED-BY-SRO"), events[1]
# 前三轮评测（Phase 0 / standard / strategy-only）用进化出的策略；
# 第四轮是空策略对照，策略文本本来就是空的
evals = [e for e in events if e[0] == "eval"]
assert [e[2] for e in evals] == ["EVOLVED-BY-SRO"] * 3 + [""]
assert res.mode == "sro_then_rl" and res.samples["sro"] == 2
assert res.samples["initial_baseline"] == 3 and res.samples["standard"] == 3
assert res.sro_history == [{"iteration": 1, "strategy_version": 1},
                           {"iteration": 2, "strategy_version": 2}]
block = rl_summary_block(res, cfg)
assert block["mode"] == "sro_then_rl"
assert block["sro_iterations"] == res.sro_history
assert block["samples"]["sro"] == 2

# rl_only 不受影响
events.clear()
res2 = run_rl_only(eng, train, eval_set, dataset="gsm8k", eval_name="test",
                   cfg=cfg, seed=7, run_dir=os.path.join(tmp, "rl_only"),
                   skip_initial_baseline=True, run_phase2=fake_phase2,
                   phase_fn=fake_phase, endpoint_factory=FakeEndpoint)
assert res2.mode == "rl_only" and res2.samples["sro"] == 0
assert res2.sro_history is None
b2 = rl_summary_block(res2, cfg)
assert b2["mode"] == "rl_only" and "sro_iterations" not in b2
assert events[0][0] == "phase"          # 没有 SRO 段

# SRO 训练抛异常：不进 RL 段、不起端点，异常原样上抛
events.clear()


def raising_sro(train_set, n_iters=3, val_set=None):
    raise RuntimeError("sro boom")


try:
    run_rl_only(eng, train, eval_set, dataset="gsm8k", eval_name="test",
                cfg=cfg, seed=7, run_dir=os.path.join(tmp, "bad"),
                skip_initial_baseline=True, run_phase2=fake_phase2,
                phase_fn=fake_phase, endpoint_factory=FakeEndpoint,
                sro_first=True, sro_train_fn=raising_sro)
    raised = ""
except RuntimeError as e:
    raised = str(e)
assert raised == "sro boom"
assert not any(e[0] in ("phase", "serve") for e in events), events

# validate_rl 接受 sro_then_rl、拒绝拼错
c = fresh(rl_mode="sro_then_rl", rl_model_path="/m/Qwen3-1.7B")
c.validate_rl()
c.rl_mode = "sro_then_r1"
try:
    c.validate_rl(); bad = ""
except ValueError as e:
    bad = str(e)
assert "sro_then_rl" in bad

# main 接线：--rl-mode sro_then_rl → _run_rl_dataset(sro_first) → history.json
import main as m
import sro.datasets as D
import sro.llm as L

L.Embedder = type("E", (), {})          # 占位：run_dataset 里建引擎不加载真 embedder
from request_probe import FakeEmbedder
L.Embedder = FakeEmbedder
L._get_task_client = lambda: RecordingClient()
tiny = [TrainSample(f"q{i}", "42", "numeric", "gsm8k") for i in range(4)]
saved_load = D.load
D.load = lambda dataset, **kw: (list(tiny), list(tiny), list(tiny))
saved_pipeline = (P.run_rl_phase, P.VllmEndpoint)


def fake_phase_mod(engine, tr, c, *, dataset, seed, run_dir):
    os.makedirs(os.path.join(run_dir, "adapter"), exist_ok=True)
    return phase_result(run_dir)


P.run_rl_phase, P.VllmEndpoint = fake_phase_mod, FakeEndpoint
single = m.get_config()
saved_single = (single.rl_mode, single.rl_model_path)
single.rl_mode, single.rl_model_path = "sro_then_rl", "/m/Qwen3-1.7B"
# 假 SRO 训练挂在引擎类上：run_dataset 内联建引擎，实例属性够不着
saved_tar = m.SROEngine.train_and_reflect


def fake_tar(self, train_set, n_iters=3, candidates_per_iter=2, verbose=True,
             val_set=None):
    self.task_lm.strategy = Strategy(text="EVOLVED", version=1)
    return [{"iteration": 1, "strategy_version": 1, "accuracy": 1.0}]


m.SROEngine.train_and_reflect = fake_tar
try:
    out = os.path.join(tmp, "main_sro_rl")
    m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, out, "classic", False)
    s = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
    h = json.load(open(os.path.join(out, "history.json"), encoding="utf-8"))
finally:
    P.run_rl_phase, P.VllmEndpoint = saved_pipeline
    single.rl_mode, single.rl_model_path = saved_single
    m.SROEngine.train_and_reflect = saved_tar
    D.load = saved_load

assert s["rl"]["mode"] == "sro_then_rl"
assert s["rl"]["sro_iterations"] == [{"iteration": 1, "strategy_version": 1,
                                      "accuracy": 1.0}]
assert h == s["rl"]["sro_iterations"]
# 顶层 iterations 是 history 的投影（固定键集），逐轮 iteration/accuracy 对得上
assert len(s["iterations"]) == len(h)
assert [(x["iteration"], x["accuracy"]) for x in s["iterations"]] ==        [(x["iteration"], x["accuracy"]) for x in h]

print("sro_then_rl: OK (orchestration / strategy handoff / samples / summary / main wiring)")
