# -*- coding: utf-8 -*-
"""反思 prompt 不做任何削减或截断（用户 2026-12-11 定）。

背景：为了让本地 Qwen3-8B（窗口 40960）当反思模型，先后加过三版"上下文
预算"——按字符估计截断、按 tokenizer 计数截断、答案字段截到 200 字符。
它们都会让反思模型看不到完整轨迹。用户改用大上下文反思模型，要求代码
回到截断之前的状态，算法效果不降低；那些机制已全部移除。

本文件守住这个状态：
  - GEPA 策略反思里每条轨迹完整出现，没有截断标记；
  - 规律提取只按原有的固定长度取摘录（basic 200 / rich 2000 字符），答案
    字段原样、不限长；
  - 没有 `_reflection_window` 这类预算入口；
  - max_model_len 只发给 vLLM 端点（远程反思模型设 REFLECTION_MAX_CONTEXT_LEN
    不会因此被 API 拒绝）。

    python tests/test_reflection_budget.py

假客户端，不触网、不用 GPU。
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
from sro.llm import ReflectionLM

rec = RecordingClient(raw="NEW STRATEGY TEXT")
_saved_client_factory = L._get_reflection_client
L._get_reflection_client = lambda: rec


def traces_with(traj: str, n: int = 3, answer: str = "1"):
    return [Trace(problem=f"q{i}", trajectory=traj, query=f"q{i}",
                  result=Result(answer=answer, correct=False),
                  context={"gold_answer": "2"}) for i in range(n)]


def quiet(fn, *args, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*args, **kw)
    return out, buf.getvalue()


try:
    lm = ReflectionLM(embedder=FakeEmbedder())
    parent = Strategy(text="S" * 20000, version=0)

    # ---- 没有任何预算/截断入口 ----
    for name in ("_reflection_window", "_token_counter", "_trace_budget",
                 "_call_with_context_retry", "_render_gepa_reflection"):
        check(f"no {name}", hasattr(lm, name), False)
    for name in ("_cut_to_tokens", "_short_answer", "_answer_field", "_approx_tokens"):
        check(f"no module-level {name}", hasattr(L, name), False)

    # ---- GEPA 策略反思：轨迹完整、无截断标记 ----
    rec.requests.clear()
    big_traj = "".join(f"step {i}: think and compute carefully. " for i in range(12000))
    big = traces_with(big_traj, 5)
    res, out = quiet(lm.reflect_gepa, parent, big, 1)
    user = rec.requests[-1]["user"]
    check("gepa returns reflection output", res, "NEW STRATEGY TEXT")
    check("gepa: each trajectory appears in full", user.count(big_traj), 5)
    check("gepa: no truncation marker", "truncated" in user.lower(), False)
    check("gepa: no truncation log", "truncated" in out.lower(), False)
    check("gepa: parent strategy in full", parent.text in user, True)

    # ---- 找不到终答时答案是整段原文：原样进入 prompt，不限长 ----
    raw = "<think>\nlet me think " + "".join(f"case {j}. " for j in range(8000))
    unfinished = traces_with(raw, 1, answer=raw)
    check("extraction fallback is the whole output",
          L.TaskLM.extract_answer(raw) == raw.strip(), True)
    rec.requests.clear()
    quiet(lm.reflect_gepa, parent, unfinished, 1)
    user = rec.requests[-1]["user"]
    # reasoning 一次 + "Model's answer" 一次 + "Got '…'" 一次
    check("whole-output answer is not clamped", user.count(raw), 3)

    # ---- 规律提取：固定的原有摘录长度 ----
    for mode, n_chars in (("basic", 200), ("rich", 2000)):
        lm.pattern_gen_mode = mode
        rec.requests.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            lm.reflect(big, strategy_text="Be careful.")
        check(f"{mode} mode made requests", len(rec.requests) > 0, True)
        check(f"{mode}: no truncation marker",
              any("truncated" in r["user"].lower() for r in rec.requests), False)
        if mode == "rich":
            check("rich: 2000-char excerpt", any(big_traj[:2000] in r["user"] for r in rec.requests), True)
            check("rich: not the whole trajectory", any(big_traj in r["user"] for r in rec.requests), False)
    lm.pattern_gen_mode = "basic"

    # ---- max_model_len 只发给 vLLM 端点 ----
    def kw(client, ctx):
        k = client.build_api_kwargs("m", temperature=0.0, max_tokens=1024,
                                   enable_thinking=False, max_context_len=ctx,
                                   extra_params="")
        return dict(k, **k.get("extra_body", {}))

    vllm_http = L._OpenAIClient(base_url="http://10.0.0.5:8000/v1", api_key="x")
    remote = L._OpenAIClient(base_url="https://api.example.com/v1", api_key="x", backend="other")
    check("vllm endpoint gets max_model_len", kw(vllm_http, 131072)["max_model_len"], 131072)
    check("remote api: no max_model_len", "max_model_len" in kw(remote, 200000), False)
    check("zero context: nothing sent", "max_model_len" in kw(remote, 0), False)
finally:
    L._get_reflection_client = _saved_client_factory

if FAILS:
    print(f"reflection (no truncation): {len(FAILS)} FAILED")
    for f in FAILS:
        print("  " + f)
    sys.exit(1)
print("reflection (no truncation): OK")
