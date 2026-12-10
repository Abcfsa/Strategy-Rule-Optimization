# -*- coding: utf-8 -*-
"""反思 prompt 的上下文预算（真机 2026-12-10：父策略 + 整段轨迹撑爆
Qwen3-8B 的 40960 窗口，VLLMValidationError）。

覆盖：_cut_to_tokens 的头尾保留与 token 上限；reflect_gepa 在长轨迹下
把 prompt 压到窗口内并保留每条轨迹的头尾；短轨迹原样不动；CJK 密集
文本；显式窗口 REFLECTION_MAX_CONTEXT_LEN；预算耗尽时的告警。

    python tests/test_reflection_budget.py

假反思客户端（记录 prompt），不触网、不用 GPU。
"""
from __future__ import annotations

import contextlib
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from request_probe import FakeEmbedder, RecordingClient, pin_env

pin_env()
FAILS = []


def check(name, got, want):
    if got != want:
        FAILS.append(f"{name}: got {got!r}, want {want!r}")


import sro.llm as L
from sro import Result, Strategy, Trace
from sro.llm import ReflectionLM, _approx_tokens, _cut_to_tokens

rec = RecordingClient(raw="NEW STRATEGY TEXT")
_saved_client_factory = L._get_reflection_client
L._get_reflection_client = lambda: rec


def traces_with(traj: str, n: int = 3):
    return [Trace(problem=f"q{i}", trajectory=traj, query=f"q{i}",
                  result=Result(answer="1", correct=False),
                  context={"gold_answer": "2"}) for i in range(n)]


try:
    lm = ReflectionLM(embedder=FakeEmbedder())
    parent = Strategy(text="S" * 20000, version=0)

    # ---- _cut_to_tokens：预算内原样；超预算保留头尾且不超 ----
    short = "abc " * 100
    check("cut noop", _cut_to_tokens(short, 10_000), short)
    long_ascii = "".join(f"step {i} compute. " for i in range(40000))
    cut = _cut_to_tokens(long_ascii, 4000)
    check("cut head kept", cut.startswith(long_ascii[:200]), True)
    check("cut tail kept", cut.endswith(long_ascii[-200:]), True)
    check("cut marker", "truncated to fit the context window" in cut, True)
    check("cut under budget", _approx_tokens(cut) <= 4200, True)
    cjk = "推理步骤说明。" * 40000
    cut_cjk = _cut_to_tokens(cjk, 3000)
    check("cjk head kept", cut_cjk.startswith(cjk[:100]), True)
    check("cjk under budget", _approx_tokens(cut_cjk) <= 3200, True)

    # ---- 短轨迹：原样，无截断标记 ----
    rec.requests.clear()
    small = traces_with("short reasoning " * 50)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        lm.reflect_gepa(parent, small, 1)
    user = rec.requests[-1]["user"]
    check("small intact", "short reasoning " * 50 in user, True)
    check("small no marker", "truncated to fit" in user, False)
    check("small no log", "trajectories truncated" in buf.getvalue(), False)

    # ---- 长轨迹（真机场景）：压进窗口，保留每条轨迹的头尾 ----
    rec.requests.clear()
    big_traj = "".join(f"step {i}: think and compute carefully. " for i in range(12000))
    big = traces_with(big_traj)                       # ~ 500k 字符 ≈ 12 万 token/条
    raw_total = 3 * _approx_tokens(big_traj)
    check("raw prompt would overflow", raw_total > 40960, True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        lm.reflect_gepa(parent, big, 1)
    user = rec.requests[-1]["user"]
    window = lm._reflection_window()
    check("default window", window, 32768)
    check("prompt fits", _approx_tokens(user) < window - lm.max_tokens, True)
    check("head kept", big_traj[:200] in user, True)
    check("tail kept", user.count(big_traj[-200:]), 3)      # 每条轨迹的结尾都在
    check("marker count", user.count("truncated to fit the context window"), 3)
    check("log printed", "trajectories truncated" in buf.getvalue(), True)
    check("parent strategy kept", parent.text in user, True)

    # ---- 显式窗口：REFLECTION_MAX_CONTEXT_LEN ----
    cfg = L.get_config()
    lm_small = ReflectionLM(embedder=FakeEmbedder())
    lm_small.max_context_len = 8192
    rec.requests.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        lm_small.reflect_gepa(Strategy(text="S" * 3000, version=0), big, 1)
    check("explicit window", lm_small._reflection_window(), 8192)
    check("explicit fits", _approx_tokens(rec.requests[-1]["user"]) < 8192 - lm_small.max_tokens, True)

    # ---- CJK 密集轨迹 ----
    rec.requests.clear()
    cjk_big = traces_with(cjk)
    with contextlib.redirect_stdout(io.StringIO()):
        lm.reflect_gepa(parent, cjk_big, 1)
    check("cjk prompt fits", _approx_tokens(rec.requests[-1]["user"]) < window - lm.max_tokens, True)

    # ---- 预算耗尽：父策略本身占满窗口 -> 告警 + 每条 256 ----
    huge_parent = Strategy(text="策" * 40000, version=0)   # ~4 万 token，超过默认窗口
    check("exhausted per-trace", lm._trace_budget(3, huge_parent.text), 256)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        lm._trace_budget(3, huge_parent.text)
    check("exhausted warns", "nearly exhausted" in buf.getvalue()
          and "MAX_PROMPT_LENGTH" in buf.getvalue(), True)

    # ---- 旧行为保持：不传 fixed_text 不截断、也不打截断日志 ----
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        legacy = lm._build_diagnostic_feedback(big)
    check("legacy no cut", legacy.count(big_traj), 3)
    check("legacy no log", "truncated" in buf.getvalue(), False)
finally:
    L._get_reflection_client = _saved_client_factory

if FAILS:
    print(f"reflection budget: {len(FAILS)} FAILED")
    for f in FAILS:
        print("  " + f)
    sys.exit(1)
print("reflection budget: OK (cut / window fit / head+tail kept / explicit window / exhausted warning)")
