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

# 思考预算 >0：告警一次并按 0 处理（两段式未实现）
import contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    tc.chat("m", "s", "u", temperature=0.0, max_tokens=128,
            enable_thinking=True, thinking_budget=64)
    tc.chat("m", "s", "u", temperature=0.0, max_tokens=128,
            enable_thinking=True, thinking_budget=64)
check("budget warn once", buf.getvalue().count("[WARN]"), 1)
check("budget warn text", "two-pass thinking budget" in buf.getvalue(), True)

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
