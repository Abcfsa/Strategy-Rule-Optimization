# -*- coding: utf-8 -*-
"""Mock tests for the backend-aware client (vLLM / Zhipu); no server needed."""
import io, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
os.environ["OPENAI_API_KEY"] = "sk-test"
os.environ["OPENAI_BASE_URL"] = "http://localhost:8000/v1"

from sro.llm import _OpenAIClient, TaskLM, ReflectionLM
from sro.config import get_config

# ---- backend detection ----
assert _OpenAIClient._detect_backend("http://localhost:8000/v1") == "vllm"
assert _OpenAIClient._detect_backend("http://gpu-box:8000/v1") == "vllm"
assert _OpenAIClient._detect_backend("http://localhost:11434/v1") == "ollama"
assert _OpenAIClient._detect_backend("http://my-ollama:11434/v1") == "ollama"
assert _OpenAIClient._detect_backend("https://api.openai.com/v1") == "other"
assert _OpenAIClient._detect_backend("http://x:9999/v1", "vllm") == "vllm"  # explicit override
print("backend detection: OK")

# ---- vllm kwargs: chat_template_kwargs, no reasoning_effort hack ----
c = _OpenAIClient(base_url="http://localhost:8000/v1", api_key="sk-test")
assert c.backend == "vllm"
kw = c.build_api_kwargs("Qwen/Qwen3-8B", temperature=0.0, max_tokens=4096,
                        enable_thinking=True, max_context_len=0, extra_params="")
assert kw["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
assert "reasoning_effort" not in kw
kw_off = c.build_api_kwargs("Qwen/Qwen3-8B", temperature=0.0, max_tokens=4096,
                            enable_thinking=False, max_context_len=0, extra_params="")
assert kw_off["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
assert "reasoning_effort" not in kw_off, "vllm must not use ollama's none hack"
# vllm: no forced streaming
assert c._needs_stream(kw) is False
assert c._needs_stream(dict(kw, stream=True)) is True
print("vllm kwargs + stream logic: OK")

# ---- ollama path unchanged ----
co = _OpenAIClient(base_url="http://localhost:11434/v1", api_key="ollama")
assert co.backend == "ollama"
kwo = co.build_api_kwargs("qwen3:8b", temperature=0.0, max_tokens=4096,
                          enable_thinking=False, max_context_len=0, extra_params="")
assert kwo.get("reasoning_effort") == "none", "ollama none hack must stay"
kwo_on = co.build_api_kwargs("qwen3:8b", temperature=0.0, max_tokens=4096,
                             enable_thinking=True, max_context_len=0, extra_params="")
# openai SDK present -> extra_body path -> stream forced; absent -> v0 top-level path
if co._sdk_major() >= 1:
    assert co._needs_stream(kwo_on) is True, "ollama thinking still streams"
else:
    assert kwo_on.get("enable_thinking") is True  # v0 top-level injection (pre-existing)
print("ollama path unchanged: OK")

# ---- zhipu path: thinking.type switch, no inert `reasoning`, no forced stream ----
def _field(kw, name):
    """读注入的字段：SDK v1+ 在 extra_body，v0 在顶层。"""
    if _OpenAIClient._sdk_major() >= 1:
        return kw.get("extra_body", {}).get(name)
    return kw.get(name)

def _has_field(kw, name):
    if _OpenAIClient._sdk_major() >= 1:
        return name in kw.get("extra_body", {})
    return name in kw

assert _OpenAIClient._detect_backend("https://open.bigmodel.cn/api/paas/v4") == "zhipu"
assert _OpenAIClient._detect_backend("https://open.bigmodel.cn/api/coding/paas/v4") == "zhipu"
cz = _OpenAIClient(base_url="https://open.bigmodel.cn/api/paas/v4", api_key="sk-test")
assert cz.backend == "zhipu"
kz_off = cz.build_api_kwargs("glm-4.6", temperature=0.0, max_tokens=4096,
                             enable_thinking=False, max_context_len=0, extra_params="")
assert _field(kz_off, "thinking") == {"type": "disabled"}
assert not _has_field(kz_off, "reasoning"), "zhipu ignores `reasoning`; must not be sent"
assert "reasoning_effort" not in kz_off
kz_on = cz.build_api_kwargs("glm-4.6", temperature=0.0, max_tokens=4096,
                            enable_thinking=True, max_context_len=0, extra_params="")
assert _field(kz_on, "thinking") == {"type": "enabled"}
assert not _has_field(kz_on, "reasoning")
# zhipu: no forced streaming
assert cz._needs_stream(kz_on) is False and cz._needs_stream(kz_off) is False
# explicit thinking in EXTRA_PARAMS wins; no stray auto-injected fields
kz_ov = cz.build_api_kwargs("glm-4.6", temperature=0.0, max_tokens=4096,
                            enable_thinking=False, max_context_len=0,
                            extra_params='{"thinking": {"type": "enabled"}}')
assert _field(kz_ov, "thinking") == {"type": "enabled"}
assert not _has_field(kz_ov, "reasoning")
# non-glm model on a zhipu endpoint keeps the generic path
kz_q = cz.build_api_kwargs("qwen3:8b", temperature=0.0, max_tokens=4096,
                           enable_thinking=False, max_context_len=0, extra_params="")
assert kz_q.get("reasoning_effort") == "none" and not _has_field(kz_q, "thinking")
# glm model on a NON-zhipu endpoint keeps the old `reasoning` field (unchanged)
cg = _OpenAIClient(base_url="https://api.openai.com/v1", api_key="sk-test")
assert cg.backend == "other"
kg = cg.build_api_kwargs("glm-4.6", temperature=0.0, max_tokens=4096,
                         enable_thinking=False, max_context_len=0, extra_params="")
assert _field(kg, "reasoning") is False and not _has_field(kg, "thinking")
print("zhipu path + generic glm path regression: OK")

# ---- mock vllm server responses ----
class FakeMessage:
    """field="reasoning_content"：vLLM 0.10 及多数其他服务的响应；
    field="reasoning"：vLLM 0.32 起的响应（思考在 reasoning，没有 reasoning_content）。"""
    def __init__(self, content, reasoning=None, field="reasoning_content"):
        self.content = content
        setattr(self, field, reasoning)

class FakeChoice:
    def __init__(self, content, reasoning=None, finish="stop", field="reasoning_content"):
        self.message = FakeMessage(content, reasoning, field)
        self.finish_reason = finish

class FakeResp:
    def __init__(self, content, reasoning=None, finish="stop", field="reasoning_content"):
        self.choices = [FakeChoice(content, reasoning, finish, field)]

class FakeCompletions:
    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []
    def create(self, **kw):
        self.calls.append(kw)
        return self.scripted.pop(0)

class FakeChat:
    def __init__(self, comp): self.completions = comp
class FakeClient:
    def __init__(self, comp): self.chat = FakeChat(comp)

# case 1: non-budget, thinking on, reasoning separated -> recombined trajectory
comp = FakeCompletions([FakeResp("Answer: 42", reasoning="2+2=4, times 10...")])
c._client = FakeClient(comp); c.is_real = True
out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=True, max_tokens=4096)
assert out == "<think>\n2+2=4, times 10...\n</think>\n\nAnswer: 42"
assert comp.calls[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
print("vllm reasoning recombination: OK")

# case 2: thinking off -> plain content, no think wrapper
comp = FakeCompletions([FakeResp("Answer: 42")])
c._client = FakeClient(comp)
out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=False, max_tokens=4096)
assert out == "Answer: 42"
print("vllm no-thinking plain path: OK")

# case 3: budget, thinking finishes naturally (stop) -> single call
comp = FakeCompletions([FakeResp("Answer: 7", reasoning="short think", finish="stop")])
c._client = FakeClient(comp)
out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=True,
             max_tokens=4096, thinking_budget=2048)
assert len(comp.calls) == 1
assert comp.calls[0]["max_tokens"] == 2048
assert out == "<think>\nshort think\n</think>\n\nAnswer: 7"
print("budget natural-finish single call: OK")

# case 4: budget exceeded (length) -> two-stage with official close injection
comp = FakeCompletions([
    FakeResp("", reasoning="long unfinished thinking", finish="length"),
    FakeResp("Answer: 99", finish="stop"),
])
c._client = FakeClient(comp)
out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=True,
             max_tokens=4096, thinking_budget=2048)
assert len(comp.calls) == 2
k1, k2 = comp.calls
assert k1["max_tokens"] == 2048
assert k2["max_tokens"] == 2048  # 4096-2048
assert k2["extra_body"]["continue_final_message"] is True
assert k2["extra_body"]["add_generation_prompt"] is False
assert k2["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
last_msg = k2["messages"][-1]
assert last_msg["role"] == "assistant"
assert "long unfinished thinking" in last_msg["content"]
assert "Considering the limited time" in last_msg["content"]
assert "</think>" in last_msg["content"]
assert out == "<think>\nlong unfinished thinking\n</think>\n\nAnswer: 99"
print("budget two-stage injection: OK")

# case 5: budget >= max_tokens or 0 -> normal path (no two-stage)
comp = FakeCompletions([FakeResp("A", reasoning="r")])
c._client = FakeClient(comp)
c.chat("Qwen/Qwen3-8B", "s", "u", enable_thinking=True, max_tokens=2048, thinking_budget=2048)
assert len(comp.calls) == 1 and comp.calls[0]["max_tokens"] == 2048
print("budget boundary (>=max) falls back: OK")

# ---- server-side replay of continue_final_message (Qwen3 chat template + transformers) ----
# vLLM 0.34 把聊天模板渲染交给 transformers。continue_final_message=True 时它给最后
# 一条消息尾部加一个标记、整段过一遍聊天模板，然后要求"原消息内容"原样出现在渲染
# 结果里，否则报 400：
#   "continue_final_message is set but the final message does not appear in the chat"
# 上面的用例 1–5 只验证了"客户端发了什么"，没有回放"服务端收下后怎么处理"，所以没抓到
# 2026-11-26 的线上 400。这里按 transformers v5.22 render_jinja_template 的同一套步骤
# 回放，模板用真实的 Qwen3 tokenizer_config（tests/fixtures）。
try:
    from jinja2.sandbox import SandboxedEnvironment
    _HAVE_JINJA = True
except Exception:
    _HAVE_JINJA = False

_TAG = "CONTINUE_FINAL_MESSAGE_TAG "

def _replay_continue_final_message(messages):
    """回放服务端对 continue_final_message 请求的处理；校验不过时抛 ValueError（即线上的 400）。

    步骤同 transformers.utils.chat_template_utils.render_jinja_template。
    返回服务端最终送给模型的 prompt。
    """
    fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "fixtures", "qwen3_chat_template.jinja")
    with open(fixture, encoding="utf-8") as fh:
        tpl_text = fh.read()
    env = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    chat = [dict(m) for m in messages]
    final_message = chat[-1]["content"]
    chat[-1]["content"] = final_message + _TAG
    rendered = env.from_string(tpl_text).render(
        messages=chat, add_generation_prompt=False, enable_thinking=False)
    if final_message.strip() not in rendered or _TAG.strip() not in rendered:
        raise ValueError(
            "continue_final_message is set but the final message does not appear "
            "in the chat after applying the chat template!")
    tag_loc = rendered.rindex(_TAG.strip())
    if rendered[tag_loc: tag_loc + len(_TAG)] == _TAG:
        return rendered[:tag_loc]
    return rendered[:tag_loc].rstrip()

if _HAVE_JINJA:
    # case 7a: 服务端启用了 reasoning parser。它返回的是 <think> 与 </think> 之间的
    # 原文，开头带一个换行（模型输出 "<think>\n…"）——不是去掉首尾空白的文本。
    raw_reasoning = "\nOkay, the user asks 1+1.\n1+1 = 2. Next I need to"
    comp = FakeCompletions([
        FakeResp(None, reasoning=raw_reasoning, finish="length"),
        FakeResp("The answer is 2.", finish="stop"),
    ])
    c._client = FakeClient(comp)
    out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=True,
                 max_tokens=4096, thinking_budget=2048)
    prefix = comp.calls[1]["messages"][-1]["content"]
    prompt = _replay_continue_final_message(comp.calls[1]["messages"])  # 修复前在这里抛 400
    assert prompt.endswith(prefix), "server must continue exactly the prefix we sent"
    assert prompt.endswith(_OpenAIClient._QWEN3_BUDGET_CLOSE)
    assert out.endswith("\n</think>\n\nThe answer is 2.") and "1+1 = 2. Next I need to" in out
    print("continue_final_message survives the server check (reasoning parser on): OK")

    # case 7b: 服务端没启用 reasoning parser，思考留在 content 里。修复前这里既通不过
    # 校验，又把已有的思考全部丢掉。
    raw_output = "<think>\nOkay, the user asks 1+1.\n1+1 = 2. Next I need to"
    comp = FakeCompletions([
        FakeResp(raw_output, finish="length"),
        FakeResp("The answer is 2.", finish="stop"),
    ])
    c._client = FakeClient(comp)
    out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=True,
                 max_tokens=4096, thinking_budget=2048)
    prefix = comp.calls[1]["messages"][-1]["content"]
    assert "1+1 = 2. Next I need to" in prefix, "existing thinking must be kept in the prefix"
    prompt = _replay_continue_final_message(comp.calls[1]["messages"])
    assert prompt.endswith(prefix)
    assert out.endswith("\n</think>\n\nThe answer is 2.") and "1+1 = 2. Next I need to" in out
    print("continue_final_message survives the server check (no reasoning parser): OK")

    # case 8: vLLM 0.32 起响应里的思考字段改名为 reasoning（reasoning_content 只作为请求侧的
    # 弃用别名保留）。只读 reasoning_content 会把思考读成空。真机 2026-11-29 上的 400：
    # 第一段的思考读成空 → 续写前缀成了 "<think>\n\nConsidering…"；聊天模板把思考段首尾的
    # 换行归一化之后，原消息在渲染结果里找不到。
    # 8a: 不走预算的调用也要把思考轨迹重组出来
    comp = FakeCompletions([FakeResp("Answer: 42", reasoning="2+2=4, times 10...", field="reasoning")])
    c._client = FakeClient(comp)
    out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=True, max_tokens=4096)
    assert out == "<think>\n2+2=4, times 10...\n</think>\n\nAnswer: 42", out
    # 8b: 走预算：第一段的思考要从 reasoning 里读出来并带进续写前缀
    comp = FakeCompletions([
        FakeResp(None, reasoning="\nOkay, the user asks 1+1.\n1+1 = 2. Next I need to",
                 finish="length", field="reasoning"),
        FakeResp("The answer is 2.", finish="stop", field="reasoning"),
    ])
    c._client = FakeClient(comp)
    out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=True,
                 max_tokens=4096, thinking_budget=2048)
    prefix = comp.calls[1]["messages"][-1]["content"]
    assert "1+1 = 2. Next I need to" in prefix, prefix          # 修复前：思考为空，前缀里没有它
    assert _replay_continue_final_message(comp.calls[1]["messages"]).endswith(prefix)
    assert out.endswith("\n</think>\n\nThe answer is 2.") and "1+1 = 2. Next I need to" in out, out
    # 8c: 第一段确实读不到思考（修复前在 vLLM 0.32 上的情形）：前缀不能留下 "<think>\n\n"，
    #     要能过服务端校验
    comp = FakeCompletions([
        FakeResp(None, reasoning=None, finish="length"),
        FakeResp("The answer is 2.", finish="stop"),
    ])
    c._client = FakeClient(comp)
    out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=True,
                 max_tokens=4096, thinking_budget=2048)
    prefix = comp.calls[1]["messages"][-1]["content"]
    assert prefix.startswith("<think>\nConsidering the limited time"), prefix   # 修复前是 "<think>\n\nConsidering…"
    assert _replay_continue_final_message(comp.calls[1]["messages"]).endswith(prefix)   # 修复前在这里抛（线上的 400）
    assert out == "<think>\n\n</think>\n\nThe answer is 2.", out
    # 8d: 续写段的前缀已经闭合 </think>，生成出来的一切都是答案；服务端若把续写内容放进了
    #     思考字段（content 为空），不能当成空回答
    comp = FakeCompletions([
        FakeResp(None, reasoning="\npartial thinking", finish="length", field="reasoning"),
        FakeResp(None, reasoning="The answer is 2.", finish="stop", field="reasoning"),
    ])
    c._client = FakeClient(comp)
    out = c.chat("Qwen/Qwen3-8B", "sys", "user", enable_thinking=True,
                 max_tokens=4096, thinking_budget=2048)
    assert out.endswith("</think>\n\nThe answer is 2.") and "partial thinking" in out, out
    print("vLLM 0.32 `reasoning` field (recombination + budget prefix): OK")
else:
    print("SKIP continue_final_message replay: jinja2 not installed")

# case 6: zhipu chat() -> non-stream, content only (no think recombination)
comp = FakeCompletions([FakeResp("Answer: 42", reasoning="dropped on zhipu path")])
cz._client = FakeClient(comp); cz.is_real = True
out = cz.chat("glm-4.6", "sys", "user", enable_thinking=True, max_tokens=4096)
assert len(comp.calls) == 1
assert comp.calls[0].get("stream") is not True
assert _field(comp.calls[0], "thinking") == {"type": "enabled"}
assert out == "Answer: 42"
print("zhipu chat() non-stream path: OK")

# ---- LM wiring ----
cfg = get_config()
assert cfg.task_thinking_budget == 0
t = TaskLM(thinking_budget=1024)
assert t.thinking_budget == 1024
r = ReflectionLM(thinking_budget=512)
assert r.thinking_budget == 512
t0 = TaskLM(); r0 = ReflectionLM()
assert t0.thinking_budget == 0 and r0.thinking_budget == 0
print("LM thinking_budget wiring: OK")

from sro.engine import SROEngine
e = SROEngine(task_thinking_budget=2048, reflection_thinking_budget=1024)
assert e.task_lm.thinking_budget == 2048
assert e.reflection_lm.thinking_budget == 1024
print("engine wiring: OK")

print("\nALL VLLM ADAPTATION TESTS PASSED")
