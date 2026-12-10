# -*- coding: utf-8 -*-
"""反思 prompt 的上下文预算（真机 2026-12-10 两次踩坑）。

第一次：reflect_gepa 把父策略 + 整段轨迹拼进 prompt，超过 Qwen3-8B 的
40960 窗口。第二次：按"4 字符 1 token"截断后估计 ~2.9 万，实际仍 >=40961
（数学密集文本约 2.9 字符 1 token），且引擎遇到异常直接终止进化循环。

覆盖：保守的 token 粗估；_cut_to_tokens 头尾保留与上限；长轨迹压进窗口
且每条轨迹头尾都在；短轨迹原样；显式窗口；预算耗尽告警；溢出时减半重试
（恢复 / 一直溢出则上抛 / 非溢出异常不重试）；NPO 教师提示同样受限。

    python tests/test_reflection_budget.py

假反思客户端（记录 prompt、可按次注入溢出异常），不触网、不用 GPU。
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
from sro.llm import (ReflectionLM, _approx_tokens, _cut_to_tokens,
                     _is_context_overflow)

OVERFLOW_MSG = ("This model's maximum context length is 40960 tokens. However, your "
                "prompt contains at least 40961 input tokens, which exceeds this limit "
                "even without any output tokens. Please reduce the length of the input "
                "prompt. (parameter=input_tokens, value=40961)")


class FlakyClient(RecordingClient):
    """前 fail_times 次调用抛 given 异常，之后正常返回。"""

    def __init__(self, fail_times: int, error: Exception, raw: str = "NEW STRATEGY TEXT"):
        super().__init__(raw=raw)
        self.fail_times, self.error, self.calls = fail_times, error, 0

    def chat(self, model, system, user, **kwargs):
        self.requests.append({"model": model, "system": system, "user": user})
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        return self.raw


def traces_with(traj: str, n: int = 3):
    return [Trace(problem=f"q{i}", trajectory=traj, query=f"q{i}",
                  result=Result(answer="1", correct=False),
                  context={"gold_answer": "2"}) for i in range(n)]


def quiet(lm, *args, **kw):
    """调用并吞掉打印，返回 (返回值, 输出文本)。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = lm(*args, **kw)
    return out, buf.getvalue()


_saved_client_factory = L._get_reflection_client
client = FlakyClient(0, None)
L._get_reflection_client = lambda: client

try:
    lm = ReflectionLM(embedder=FakeEmbedder())
    window = lm._reflection_window()
    parent = Strategy(text="S" * 20000, version=0)

    # ---- token 粗估：保守（非 CJK 2.5 字符 1 token，CJK 1 字 1 token）----
    check("est ascii", _approx_tokens("a" * 1000), 401)
    check("est cjk", _approx_tokens("中" * 1000), 1001)
    check("overflow detect", _is_context_overflow(ValueError(OVERFLOW_MSG)), True)
    check("overflow detect http", _is_context_overflow(
        RuntimeError("maximum context length is 40960 tokens (context_length_exceeded)")), True)
    check("other error not overflow", _is_context_overflow(RuntimeError("connection reset")), False)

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
    client.requests.clear()
    small = traces_with("short reasoning " * 50)
    _, out = quiet(lm.reflect_gepa, parent, small, 1)
    user = client.requests[-1]["user"]
    check("small intact", "short reasoning " * 50 in user, True)
    check("small no marker", "truncated to fit" in user, False)
    check("small no log", "trajectories truncated" in out, False)

    # ---- 长轨迹（真机场景）：压进窗口，保留每条轨迹的头尾 ----
    client = FlakyClient(0, None)
    L._get_reflection_client = lambda: client
    big_traj = "".join(f"step {i}: think and compute carefully. " for i in range(12000))
    big = traces_with(big_traj)                       # ~ 50 万字符
    check("raw prompt would overflow", 3 * _approx_tokens(big_traj) > 40960, True)
    _, out = quiet(lm.reflect_gepa, parent, big, 1)
    user = client.requests[-1]["user"]
    check("default window", window, 32768)
    check("prompt fits", _approx_tokens(user) < window - lm.max_tokens, True)
    check("head kept", big_traj[:200] in user, True)
    check("tail kept", user.count(big_traj[-200:]), 3)      # 每条轨迹的结尾都在
    check("marker count", user.count("truncated to fit the context window"), 3)
    check("log printed", "trajectories truncated" in out, True)
    check("parent strategy kept", parent.text in user, True)
    check("single call when it fits", client.calls, 1)

    # ---- 真机场景复刻：9 条错题、默认起始策略、minibatch=15 ----
    client = FlakyClient(0, None)
    L._get_reflection_client = lambda: client
    # 非周期文本：结尾片段在全文里只出现一次，"结尾保留"才检得出
    math_traj = "".join(f"Step {i}: compute {i} * {i + 7} = {i * (i + 7)}. " for i in range(9000))
    _, out = quiet(lm.reflect_gepa, Strategy(text="You are a careful problem solver.", version=0),
                   traces_with(math_traj, 9), 1)
    user = client.requests[-1]["user"]
    # 按 2.5 字符 1 token 的保守估计也必须放得进窗口减输出预留
    check("real-machine 9 traces fits", _approx_tokens(user) < window - lm.max_tokens, True)
    check("real-machine tails kept", user.count(math_traj[-60:]), 9)

    # ---- 显式窗口：REFLECTION_MAX_CONTEXT_LEN ----
    lm_small = ReflectionLM(embedder=FakeEmbedder())
    lm_small.max_context_len = 8192
    client.requests.clear()
    quiet(lm_small.reflect_gepa, Strategy(text="S" * 3000, version=0), big, 1)
    check("explicit window", lm_small._reflection_window(), 8192)
    check("explicit fits", _approx_tokens(client.requests[-1]["user"]) < 8192 - lm_small.max_tokens, True)

    # ---- CJK 密集轨迹 ----
    client.requests.clear()
    quiet(lm.reflect_gepa, parent, traces_with(cjk), 1)
    check("cjk prompt fits", _approx_tokens(client.requests[-1]["user"]) < window - lm.max_tokens, True)

    # ---- 预算耗尽：父策略本身占满窗口 -> 告警 + 每条 256 ----
    huge_parent = Strategy(text="策" * 40000, version=0)   # ~4 万 token，超过默认窗口
    check("exhausted per-trace", lm._trace_budget(3, huge_parent.text), 256)
    _, out = quiet(lm._trace_budget, 3, huge_parent.text)
    check("exhausted warns", "nearly exhausted" in out and "MAX_PROMPT_LENGTH" in out, True)

    # ---- 旧行为保持：不传 fixed_text 不截断、也不打截断日志 ----
    legacy, out = quiet(lm._build_diagnostic_feedback, big)
    check("legacy no cut", legacy.count(big_traj), 3)
    check("legacy no log", "truncated" in out, False)

    # ---- 溢出安全网：估计偏低时减半重试，直到放得下 ----
    client = FlakyClient(2, ValueError(OVERFLOW_MSG))
    L._get_reflection_client = lambda: client
    res, out = quiet(lm.reflect_gepa, parent, big, 1)      # 长轨迹才看得出预算减半
    check("retry recovers", res, "NEW STRATEGY TEXT")
    check("retry call count", client.calls, 3)
    sizes = [_approx_tokens(r["user"]) for r in client.requests]
    check("retry shrinks", sizes[0] > sizes[1] > sizes[2], True)
    check("retry logs twice", out.count("retrying with half the trajectory budget"), 2)

    # 一直溢出：用尽 4 次后原样上抛（父策略本身放不下时不再吞）
    client = FlakyClient(99, ValueError(OVERFLOW_MSG))
    try:
        quiet(lm.reflect_gepa, parent, small, 1)
        raised = ""
    except ValueError as e:
        raised = str(e)
    check("persistent overflow raises", raised, OVERFLOW_MSG)
    check("persistent overflow attempts", client.calls, 4)

    # 非溢出异常：不重试，直接上抛
    client = FlakyClient(99, RuntimeError("connection reset"))
    try:
        quiet(lm.reflect_gepa, parent, small, 1)
        raised = ""
    except RuntimeError as e:
        raised = str(e)
    check("other error propagates", raised, "connection reset")
    check("other error one call", client.calls, 1)

    # ---- NPO 教师提示：多版本轨迹共享一个预算，同样有溢出重试 ----
    client = FlakyClient(1, ValueError(OVERFLOW_MSG))
    L._get_reflection_client = lambda: client
    npo_window = [(Strategy(text="V" * 4000, version=0), traces_with(big_traj, 4), 0.4),
                  (Strategy(text="W" * 4000, version=1), traces_with(big_traj, 4), 0.5)]
    res, out = quiet(lm.reflect_npo, npo_window)
    check("npo recovers", res, "NEW STRATEGY TEXT")
    prompts = [_approx_tokens(r["user"]) for r in client.requests]
    check("npo final prompt fits", prompts[-1] < window - lm.max_tokens, True)
    check("npo retry shrank", prompts[0] > prompts[1], True)
    check("npo all versions present", client.requests[-1]["user"].count("Prompt version"), 2)
finally:
    L._get_reflection_client = _saved_client_factory

if FAILS:
    print(f"reflection budget: {len(FAILS)} FAILED")
    for f in FAILS:
        print("  " + f)
    sys.exit(1)
print("reflection budget: OK (conservative estimate / window fit / head+tail / "
      "overflow retry / NPO)")
