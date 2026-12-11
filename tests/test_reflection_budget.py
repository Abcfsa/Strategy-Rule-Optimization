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
    check("persistent overflow attempts", client.calls, 6)      # 预算减半 4 档 + 丢轨迹 2 档

    # 非溢出异常：不重试，直接上抛
    client = FlakyClient(99, RuntimeError("connection reset"))
    try:
        quiet(lm.reflect_gepa, parent, small, 1)
        raised = ""
    except RuntimeError as e:
        raised = str(e)
    check("other error propagates", raised, "connection reset")
    check("other error one call", client.calls, 1)

    # ==== 答案字段截断（真机 2026-12-11 的真正根因）====
    # extract_answer 找不到终答标记时返回整段原文（截断的思考）。反思 prompt 的
    # 每条记录把"模型答案"写两遍，且不在轨迹预算的截断范围内。
    client = FlakyClient(0, None)
    L._get_reflection_client = lambda: client

    def truncated_trace(i):
        """开思考后被截断的输出：没有 </think>、没有终答标记，答案 = 整段原文。"""
        raw = f"<think>\nlet me think about problem {i} " + "".join(
            f"step {j}: consider case {j} and compute {j} * {i + 3}. " for j in range(6000))
        return Trace(problem=f"q{i}", trajectory=raw, query=f"q{i}",
                     result=Result(answer=raw, correct=False),
                     context={"gold_answer": "### 2"})

    raw0 = truncated_trace(0).trajectory
    check("extraction fallback is the whole output",
          L.TaskLM.extract_answer(raw0) == raw0.strip(), True)
    mixed_traces = traces_with(big_traj)[:3] + [truncated_trace(i) for i in (1, 2)]
    one_copy = _approx_tokens(truncated_trace(1).trajectory)
    check("two full copies per record would overflow", 2 * 2 * one_copy > 40960, True)

    # GEPA 策略反思
    client.requests.clear()
    res, out = quiet(lm.reflect_gepa, parent, mixed_traces, 1)
    user = client.requests[-1]["user"]
    check("gepa: long answer gone", "more chars]" in user, True)
    # 答案字段只剩前 200 字符；全文第 300–500 字符这段只应出现在 reasoning 的开头里
    span = truncated_trace(1).trajectory[300:500]
    check("gepa: answer copies are clamped", span in user and user.count(span) == 1, True)
    check("gepa: fits by estimate", _approx_tokens(user) < window - lm.max_tokens, True)

    # 规律提取：基础模式与丰富模式
    for mode, span in (("basic", 600), ("rich", 2300)):
        lm.pattern_gen_mode = mode
        client.requests.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            lm.reflect(mixed_traces, strategy_text="Be careful.")
        check(f"{mode} mode made requests", len(client.requests) > 0, True)
        check(f"{mode}: no unclamped answer",
              any(truncated_trace(1).trajectory[:span] in r["user"] for r in client.requests), False)
    lm.pattern_gen_mode = "basic"

    # 可验证 / 脱敏类任务：答案本来就是完整回答（判分对象），不能截
    response = " ".join(f"paragraph {j} of the full response. " for j in range(300))   # ~2700 字符
    verifiable = Trace(problem="q9", trajectory=response, query="q9",
                       result=Result(answer=response, correct=False),
                       context={"gold_answer": "{}", "answer_type": "verifiable"})
    check("verifiable answer is the response", L._answer_field(verifiable) == response, True)
    with contextlib.redirect_stdout(io.StringIO()):
        feedback = lm._build_diagnostic_feedback([verifiable], fixed_text="Be careful.")
    check("verifiable kept in feedback", feedback.count(response), 3)       # reasoning + 答案行 + Got '…'
    client.requests.clear()
    lm.pattern_gen_mode = "basic"
    with contextlib.redirect_stdout(io.StringIO()):
        lm.reflect([verifiable], strategy_text="Be careful.")
    check("verifiable kept in pattern prompts",
          all(response in r["user"] for r in client.requests if "Wrong answer:" in r["user"]), True)

    # 抽取型（numeric / freeform）的长答案才截
    numeric_long = Trace(problem="q8", trajectory=response, query="q8",
                         result=Result(answer=response, correct=False),
                         context={"gold_answer": "2", "answer_type": "numeric"})
    check("numeric long answer clamped", L._answer_field(numeric_long).endswith("more chars]"), True)

    # ==== 真实 tokenizer 计数（真机 2026-12-11：估计连错两次后不再猜）====
    import types
    from sro.llm import _CJK_RE
    from sro.vllm_engine import VllmInProcessClient

    # 本机没有 vllm：进程内客户端的 chat 会 import SamplingParams，给个假的
    fake_vllm = types.ModuleType("vllm")

    class _SP:
        def __init__(self, **kw):
            self.kw = kw
    fake_vllm.SamplingParams = _SP
    sys.modules["vllm"] = fake_vllm

    class ByteLevelTok:
        """复刻真机的错配：CJK 字符每个 3 个 token（字节级），其余每 4 字符 1 个。
        粗估把 CJK 按 1 个算，于是低估 3 倍。"""

        def encode(self, text, add_special_tokens=False):
            ids, other = [], 0
            for ch in text:
                if _CJK_RE.match(ch):
                    ids.extend((1, 2, 3))
                else:
                    other += 1
                    if other % 4 == 0:
                        ids.append(4)
            return ids

    class FakeEngine:
        """有 tokenizer 的离线引擎：prompt 的真实 token 数达到 LIMIT 就抛溢出。"""

        LIMIT = 40960

        def __init__(self, with_tokenizer=True):
            self.prompts, self.with_tokenizer = [], with_tokenizer

        def get_tokenizer(self):
            if not self.with_tokenizer:
                raise AttributeError("no tokenizer")
            return ByteLevelTok()

        def chat(self, messages, sampling_params=None, **kw):
            user = messages[-1]["content"]
            self.prompts.append(user)
            if len(ByteLevelTok().encode(user)) >= self.LIMIT:
                raise ValueError(OVERFLOW_MSG)

            class O:
                text, finish_reason = "NEW STRATEGY TEXT", "stop"
            return [type("R", (), {"outputs": [O()]})()]

    def real_tokens(text):
        return len(ByteLevelTok().encode(text))

    # 中英混排的轨迹：粗估 13 token、真实 30 token（和真机日志同一类错配）
    mixed = "设x为所求。计算 17*23=391，"
    check("mismatch reproduced", _approx_tokens(mixed * 100) * 2 < real_tokens(mixed * 100), True)

    def mixed_text(n):
        """非周期的混排轨迹：结尾片段在全文里只出现一次。"""
        return "".join(f"设x{i}为所求。计算 {i}*7={i * 7}，" for i in range(n))

    # 引擎取不到 tokenizer：token_count 为 None，调用方退回粗估
    check("engine without tokenizer", VllmInProcessClient(
        FakeEngine(with_tokenizer=False), "m").token_count("abc"), None)
    check("client counts", VllmInProcessClient(FakeEngine(), "m").token_count("设x为所求。"), 15)
    # HTTP 客户端：模型不是本地目录时也给不出计数
    http = L._OpenAIClient(base_url="http://127.0.0.1:9/v1", api_key="x")
    check("http no local tokenizer", http.token_count("abc"), None)

    # 远程大上下文反思模型：窗口要能调大（否则轨迹按默认 32768 被截），但
    # max_model_len 是 vLLM 参数，不能发给别的 API
    def kw(client, ctx):
        # 注入位置随 SDK 版本不同（extra_body 或顶层），两处都看
        k = client.build_api_kwargs("m", temperature=0.0, max_tokens=1024,
                                    enable_thinking=False, max_context_len=ctx,
                                    extra_params="")
        return dict(k, **k.get("extra_body", {}))
    vllm_http = L._OpenAIClient(base_url="http://10.0.0.5:8000/v1", api_key="x")
    remote = L._OpenAIClient(base_url="https://api.example.com/v1", api_key="x", backend="other")
    check("vllm endpoint gets max_model_len",
          kw(vllm_http, 131072)["max_model_len"], 131072)
    check("remote api: no max_model_len",
          "max_model_len" in kw(remote, 200000), False)
    remote_lm = ReflectionLM(embedder=FakeEmbedder())
    remote_lm.max_context_len = 200000
    check("remote window drives the budget", remote_lm._reflection_window(), 200000)
    check("remote window: no truncation needed",
          remote_lm._trace_budget(5, "Be careful.") * 5 > 150000, True)

    # ---- 场景一（真机日志的复刻）：父策略本身就放不下 ----
    # 1.2 万个汉字：粗估 1.2 万 token，真实 3.6 万；加输出预留超过 40960。
    # 旧代码在这里把轨迹截了十倍还在重试；现在发请求前就量出来，直接说明原因。
    engine = FakeEngine()
    inproc = VllmInProcessClient(engine, "m")
    L._get_reflection_client = lambda: inproc
    huge_cn = Strategy(text="策" * 12000, version=0)
    check("cn strategy real tokens", real_tokens(huge_cn.text), 36000)
    buf, err = io.StringIO(), ""
    try:
        with contextlib.redirect_stdout(buf):
            lm.reflect_gepa(huge_cn, traces_with(mixed_text(400), 5), 1)
    except RuntimeError as e:
        err = str(e)
    log = buf.getvalue()
    check("unsalvageable not sent", engine.prompts, [])       # 没有白白发出的请求
    check("unsalvageable explains", "does not fit" in err and "Shorten the" in err, True)
    check("unsalvageable real count reported",
          "counted by the tokenizer" in log and "parent strategy ~36000" in log, True)
    check("unsalvageable blames strategy", "parent strategy alone" in log, True)

    # ---- 场景二：固定部分放得下，轨迹按真实 token 截到刚好 ----
    ok_parent = Strategy(text="策" * 3000, version=0)         # 真实 9000 token
    math_traces = traces_with(mixed_text(1500), 5)            # 每条粗估 2 万、真实 4.5 万
    engine = FakeEngine()
    inproc = VllmInProcessClient(engine, "m")
    L._get_reflection_client = lambda: inproc
    res, out = quiet(lm.reflect_gepa, ok_parent, math_traces, 1)
    check("real counter: one call", len(engine.prompts), 1)
    check("real counter: result", res, "NEW STRATEGY TEXT")
    check("real counter: fits for real",
          real_tokens(engine.prompts[0]) + lm.max_tokens <= window, True)
    check("real counter: tails kept", engine.prompts[0].count(mixed_text(1500)[-24:]), 5)

    # 对照：同样的输入只按粗估（客户端给不出计数）会排出多大的 prompt
    L._get_reflection_client = lambda: RecordingClient()
    with contextlib.redirect_stdout(io.StringIO()):
        est_prompt, _ = lm._render_gepa_reflection(
            ok_parent, math_traces, lm._cluster_error_patterns(math_traces), None, 1.0, None)
    check("estimate alone would overflow", real_tokens(est_prompt) >= 40960, True)

    # ---- 场景三：有真实计数、靠丢轨迹救回来 ----
    # 父策略 1 万个汉字（真实 3 万），窗口减输出预留只剩约 8 千给 5 条轨迹
    tight = Strategy(text="策" * 10000, version=0)
    engine = FakeEngine()
    inproc = VllmInProcessClient(engine, "m")
    L._get_reflection_client = lambda: inproc
    res, out = quiet(lm.reflect_gepa, tight, traces_with(mixed_text(3000), 5), 1)
    check("tight: result", res, "NEW STRATEGY TEXT")
    check("tight: fits", all(real_tokens(p) + lm.max_tokens <= window for p in engine.prompts), True)
    check("tight: no engine errors", len(engine.prompts), 1)   # 量过才发，引擎一次没报溢出

    # ---- NPO（真实计数）：多版本轨迹共享一个预算 ----
    npo_window = [(Strategy(text="V" * 4000, version=0), traces_with(mixed_text(2000), 4), 0.4),
                  (Strategy(text="W" * 4000, version=1), traces_with(mixed_text(2000), 4), 0.5)]
    engine = FakeEngine()
    inproc = VllmInProcessClient(engine, "m")
    L._get_reflection_client = lambda: inproc
    res, out = quiet(lm.reflect_npo, npo_window)
    check("npo real counter: result", res, "NEW STRATEGY TEXT")
    check("npo real counter: fits", real_tokens(engine.prompts[-1]) + lm.max_tokens <= window, True)

    # ---- NPO 教师提示：多版本轨迹共享一个预算，同样有溢出重试（粗估路径）----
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
