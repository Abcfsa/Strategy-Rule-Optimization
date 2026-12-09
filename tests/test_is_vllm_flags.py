# -*- coding: utf-8 -*-
"""TASK_IS_VLLM / REFLECT_IS_VLLM 开关的测试。

覆盖：config 默认与环境解析；CLI 四个旗标经 _apply_rl_overrides 进单例；
true→进程内引擎客户端（同模型字符串共享一个引擎、不同模型各建一个）、
chat 走引擎且思考开关进 chat_template_kwargs、预算>0 告警一次；
false→HTTP auto 嗅探不变；shutdown 清缓存且重复安全。
引擎用假 vllm 模块注入，不加载真模型。

    python tests/test_is_vllm_flags.py

纯本地：不触网（客户端构造只建对象，不发请求）。
"""
from __future__ import annotations

import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from request_probe import pin_env

pin_env()
FAILS = []


def check(name, got, want):
    if got != want:
        FAILS.append(f"{name}: got {got!r}, want {want!r}")


# ---- config 默认与环境解析 ----
from sro.config import Config

c = Config.load()
check("default task", c.task_is_vllm, False)
check("default reflect", c.reflect_is_vllm, False)
os.environ["TASK_IS_VLLM"] = "true"
os.environ["REFLECT_IS_VLLM"] = "1"
c = Config.load()
check("env task", c.task_is_vllm, True)
check("env reflect", c.reflect_is_vllm, True)
os.environ["TASK_IS_VLLM"] = "false"
os.environ["REFLECT_IS_VLLM"] = "false"

# ---- CLI 旗标 → 单例 ----
import main as m
from sro.config import get_config

cfg = get_config()
parser = m.build_parser(cfg)
args = parser.parse_args(["--task-is-vllm", "--no-reflect-is-vllm"])
check("cli task", args.task_is_vllm, True)
check("cli reflect", args.reflect_is_vllm, False)
m._apply_rl_overrides(cfg, args)
check("singleton task", cfg.task_is_vllm, True)
check("singleton reflect", cfg.reflect_is_vllm, False)
args = parser.parse_args([])
check("cli unset task", args.task_is_vllm, None)
m._apply_rl_overrides(cfg, args)
check("unset keeps singleton", cfg.task_is_vllm, True)
cfg.task_is_vllm = cfg.reflect_is_vllm = False   # 还原

# ---- 客户端工厂：true → 进程内引擎客户端；false → HTTP auto 嗅探 ----
import sro.llm as L
import sro.vllm_engine as VE

# 假引擎：记录构造与 chat 调用，不加载真模型
built = []


class FakeLLM:
    def __init__(self, **kw):
        self.kw = kw
        self.calls = []
        built.append(self)

    def chat(self, messages, sampling_params=None, use_tqdm=False,
             chat_template_kwargs=None):
        self.calls.append({"messages": messages, "sp": sampling_params,
                           "ctk": chat_template_kwargs})

        class Out:
            text = "Answer: 42"
        return [type("R", (), {"outputs": [Out()]})()]


class FakeSamplingParams:
    def __init__(self, **kw):
        self.kw = kw

    def get(self, k, default=None):
        return self.kw.get(k, default)

    def __contains__(self, k):
        return k in self.kw


import types
fake_vllm = types.ModuleType("vllm")
fake_vllm.LLM = FakeLLM
fake_vllm.SamplingParams = FakeSamplingParams
sys.modules["vllm"] = fake_vllm

cfg.task_model = cfg.reflection_model = "/m/Qwen3-8B"
cfg.task_is_vllm = cfg.reflect_is_vllm = True
L._task_client = L._reflection_client = None
tc = L._get_task_client()
rc = L._get_reflection_client()
check("same model one engine", len(built), 1)
check("same client object", tc is rc, True)
check("in-process is_real", tc.is_real, True)
check("in-process backend", tc.backend, "vllm")
check("engine mem util", built[0].kw["gpu_memory_utilization"],
      cfg.sro_vllm_gpu_mem_util)

# chat 走引擎：思考开关进 chat_template_kwargs，输出即完整轨迹
out = tc.chat("m", "sys", "user", temperature=0.0, max_tokens=128,
              enable_thinking=False)
check("chat output", out, "Answer: 42")
check("chat ctk", built[0].calls[0]["ctk"], {"enable_thinking": False})
check("chat sp", built[0].calls[0]["sp"].kw,
      {"temperature": 0.0, "max_tokens": 128})

# 不同模型 → 第二个引擎
cfg.reflection_model = "/m/Qwen3-4B"
L._reflection_client = None
rc2 = L._get_reflection_client()
check("distinct models two engines", len(built), 2)
check("distinct clients", rc2 is tc, False)

# 量化：进 LLM 构造参数；bitsandbytes 附带 load_format；
# 同路径不同量化 → 不同引擎（缓存 key 含量化）
cfg.sro_vllm_quantization = "bitsandbytes"
L._task_client = None
tc_q = L._get_task_client()
check("quant engine built", len(built), 3)
check("quant kwarg", built[-1].kw.get("quantization"), "bitsandbytes")
check("bnb load_format", built[-1].kw.get("load_format"), "bitsandbytes")
check("quant distinct client", tc_q is tc, False)
cfg.sro_vllm_quantization = "awq"
L._task_client = None
L._get_task_client()
check("awq kwarg", built[-1].kw.get("quantization"), "awq")
check("awq no load_format", "load_format" in built[-1].kw, False)
cfg.sro_vllm_quantization = ""
L._task_client = None
tc_bf16 = L._get_task_client()
check("bf16 reuses first engine", tc_bf16 is tc, True)

# 思考预算两段式：第一段 budget 封顶；finish=length 时第二段
# continue_final_message 续写，前缀含官方收尾指令与 </think> 闭合
class BudgetLLM:
    def __init__(self, **kw):
        self.calls = []
        built.append(self)

    def chat(self, messages, sampling_params=None, use_tqdm=False,
             chat_template_kwargs=None, continue_final_message=False,
             add_generation_prompt=True):
        self.calls.append({"messages": messages, "sp": sampling_params,
                           "ctk": chat_template_kwargs,
                           "cfm": continue_final_message,
                           "agp": add_generation_prompt})
        if len(self.calls) == 1:
            # 第一段：超预算（finish=length），思考未闭合
            return [type("R", (), {"outputs": [type("O", (), {
                "text": "<think>\nlet me compute 2+2",
                "finish_reason": "length"})()]})()]
        return [type("R", (), {"outputs": [type("O", (), {
            "text": "Answer: 4", "finish_reason": "stop"})()]})()]


fake_vllm.LLM = BudgetLLM
VE.shutdown_engines()
L._task_client = None
tb = L._get_task_client()
out = tb.chat("m", "s", "u", temperature=0.0, max_tokens=128,
              enable_thinking=True, thinking_budget=64)
eng_b = built[-1]
check("budget two calls", len(eng_b.calls), 2)
check("pass1 max_tokens", eng_b.calls[0]["sp"].kw["max_tokens"], 64)
check("pass1 thinking on", eng_b.calls[0]["ctk"], {"enable_thinking": True})
c2 = eng_b.calls[1]
check("pass2 continue_final_message", c2["cfm"], True)
check("pass2 no generation prompt", c2["agp"], False)
check("pass2 thinking off", c2["ctk"], {"enable_thinking": False})
check("pass2 answer space", c2["sp"].kw["max_tokens"], 256)  # max(256, 128-64)，与 HTTP 路径同
prefix = c2["messages"][-1]["content"]
check("prefix has hint", "Considering the limited time" in prefix, True)
check("prefix closed", prefix.endswith("</think>\n\n"), True)
check("prefix keeps thinking", "let me compute 2+2" in prefix, True)
check("final text", out, prefix + "Answer: 4")

# 第一段自然收尾（finish=stop）：只调一次，原样返回
class StopLLM(BudgetLLM):
    def chat(self, messages, sampling_params=None, use_tqdm=False,
             chat_template_kwargs=None, continue_final_message=False,
             add_generation_prompt=True):
        self.calls.append({})
        return [type("R", (), {"outputs": [type("O", (), {
            "text": "<think>\ndone\n</think>\n\nAnswer: 4",
            "finish_reason": "stop"})()]})()]


fake_vllm.LLM = StopLLM
VE.shutdown_engines()
L._task_client = None
ts = L._get_task_client()
out_s = ts.chat("m", "s", "u", temperature=0.0, max_tokens=128,
                enable_thinking=True, thinking_budget=64)
check("natural stop one call", len(built[-1].calls), 1)
check("natural stop passthrough", out_s, "<think>\ndone\n</think>\n\nAnswer: 4")

# EXTRA_PARAMS 采样字段透传：top_p/top_k 进 SamplingParams；
# HTTP 专属字段（model/stream/tools）忽略；非法 JSON 告警不炸
class SPRecLLM:
    def __init__(self, **kw):
        self.sps = []
        built.append(self)

    def chat(self, messages, sampling_params=None, use_tqdm=False,
             chat_template_kwargs=None, **kw):
        self.sps.append(sampling_params)
        class O:
            text = "Answer: 42"
            finish_reason = "stop"
        return [type("R", (), {"outputs": [O()]})()]


fake_vllm.LLM = SPRecLLM
# 假 SamplingParams 记录 kwargs（上面 fake_vllm.SamplingParams 是 lambda **kw: kw）
VE.shutdown_engines()
L._task_client = None
tp = L._get_task_client()
tp.chat("m", "s", "u", temperature=0.6, max_tokens=128,
        enable_thinking=False,
        extra_params='{"top_p": 0.95, "top_k": 20, "model": "x", "stream": true}')
sp = built[-1].sps[0]
check("top_p passed", sp.get("top_p"), 0.95)
check("top_k passed", sp.get("top_k"), 20)
check("http-only ignored", "model" in sp or "stream" in sp, False)
check("temperature kept", sp.get("temperature"), 0.6)

# 非法 JSON：告警、按无 extra 跑
import contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    tp.chat("m", "s", "u", temperature=0.6, max_tokens=128,
            enable_thinking=False, extra_params="{bad json")
check("bad json warns", "Invalid EXTRA_PARAMS" in buf.getvalue(), True)
check("bad json no top_p", "top_p" in built[-1].sps[-1], False)

# 两段式也带 top_p/top_k，且 max_tokens 仍由预算控制
class BudgetSPLLM:
    def __init__(self, **kw):
        self.sps = []
        built.append(self)

    def chat(self, messages, sampling_params=None, use_tqdm=False,
             chat_template_kwargs=None, continue_final_message=False,
             add_generation_prompt=True):
        self.sps.append(sampling_params)
        if len(self.sps) == 1:
            class O:
                text = "<think>\nworking"
                finish_reason = "length"
            return [type("R", (), {"outputs": [O()]})()]
        class O2:
            text = "Answer: 4"
            finish_reason = "stop"
        return [type("R", (), {"outputs": [O2()]})()]


fake_vllm.LLM = BudgetSPLLM
VE.shutdown_engines()
L._task_client = None
tb2 = L._get_task_client()
tb2.chat("m", "s", "u", temperature=0.6, max_tokens=128,
         enable_thinking=True, thinking_budget=64,
         extra_params='{"top_p": 0.95, "top_k": 20, "max_tokens": 999}')
sps = built[-1].sps
check("budget pass1 top_p", sps[0].get("top_p"), 0.95)
check("budget pass2 top_k", sps[1].get("top_k"), 20)
check("budget pass1 tokens controlled", sps[0].get("max_tokens"), 64)
check("budget pass2 tokens controlled", sps[1].get("max_tokens"), 256)

# budget >= max_tokens 或关思考：不走两段式
fake_vllm.LLM = StopLLM
VE.shutdown_engines()
L._task_client = None
tn = L._get_task_client()
tn.chat("m", "s", "u", temperature=0.0, max_tokens=64,
        enable_thinking=True, thinking_budget=64)
check("budget==max single pass", len(built[-1].calls), 1)
check("single pass full tokens",
      built[-1].calls[0] == {}, True)   # StopLLM 记空 dict；走的是普通 chat 分支

# false → HTTP auto 嗅探（pin_env 的 base_url 是 api.openai.com → other）
cfg.task_is_vllm = cfg.reflect_is_vllm = False
L._task_client = L._reflection_client = None
check("factory task auto", L._get_task_client().backend, "other")
check("factory reflect auto", L._get_reflection_client().backend, "other")

# shutdown：清缓存、重复调用安全
VE.shutdown_engines()
VE.shutdown_engines()
check("shutdown clears", (len(VE._ENGINES), len(VE._CLIENTS)), (0, 0))

L._task_client = L._reflection_client = None
del sys.modules["vllm"]
if FAILS:
    print(f"is_vllm flags: {len(FAILS)} FAILED")
    for f in FAILS:
        print("  " + f)
    sys.exit(1)
print("is_vllm flags: OK (config / CLI / in-process engine sharing / chat / shutdown)")
