# -*- coding: utf-8 -*-
"""模型路径归一化（sro/model_path.py）的测试。

覆盖：HF 缓存表层目录 → refs/main 快照；无 refs 单快照/多快照；
快照目录与普通权重目录原样；HF id 命中本地缓存/未命中原样；
canonical key 让表层/快照/符号链接写法归一；validate_rl 与进程内
引擎缓存接入（表层目录写法可用、混写共享引擎）。

    python tests/test_model_path.py

用临时目录造假缓存结构，不触网、不加载模型。
"""
from __future__ import annotations

import io
import os
import sys
import tempfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from sro.model_path import canonical_model_key, resolve_model_path

FAILS = []


def check(name, got, want):
    if got != want:
        FAILS.append(f"{name}: got {got!r}, want {want!r}")


def raises(name, fn, frag):
    try:
        fn()
    except ValueError as e:
        if frag not in str(e):
            FAILS.append(f"{name}: message lacks {frag!r}: {e}")
        return
    FAILS.append(f"{name}: no ValueError")


tmp = tempfile.mkdtemp()
COMMIT = "b968826d9c46dd6066d109eabc6255188de91218"


def make_cache(root, name="models--Qwen--Qwen3-8B", refs=True, commits=(COMMIT,)):
    top = os.path.join(root, name)
    os.makedirs(os.path.join(top, "snapshots"), exist_ok=True)
    for c in commits:
        snap = os.path.join(top, "snapshots", c)
        os.makedirs(snap, exist_ok=True)
        with open(os.path.join(snap, "config.json"), "w") as f:
            f.write("{}")
    if refs:
        os.makedirs(os.path.join(top, "refs"), exist_ok=True)
        with open(os.path.join(top, "refs", "main"), "w") as f:
            f.write(commits[0] + "\n")
    return top


# ---- 表层目录 → refs/main 快照 ----
top = make_cache(tmp)
snap = os.path.join(top, "snapshots", COMMIT)
check("top-level via refs", resolve_model_path(top), snap)
check("trailing slash", resolve_model_path(top + os.sep), snap)

# refs 指向不存在的快照 → 报错
bad = make_cache(tmp, name="models--Qwen--Qwen3-bad")
with open(os.path.join(bad, "refs", "main"), "w") as f:
    f.write("0" * 40)
raises("dangling refs", lambda: resolve_model_path(bad), "does not exist")

# 无 refs：单快照用它，多快照报错
one = make_cache(tmp, name="models--Qwen--Qwen3-one", refs=False)
check("no refs single", resolve_model_path(one), os.path.join(one, "snapshots", COMMIT))
two = make_cache(tmp, name="models--Qwen--Qwen3-two", refs=False,
                 commits=(COMMIT, "1" * 40))
raises("no refs multi", lambda: resolve_model_path(two), "snapshots")

# 快照目录 / 普通权重目录 / HF id（无缓存）原样
check("snapshot passthrough", resolve_model_path(snap), snap)
plain = os.path.join(tmp, "plain-weights")
os.makedirs(plain)
with open(os.path.join(plain, "config.json"), "w") as f:
    f.write("{}")
check("plain dir passthrough", resolve_model_path(plain), plain)
os.environ["HF_HUB_CACHE"] = os.path.join(tmp, "empty-cache")
check("hf id no cache", resolve_model_path("Qwen/Qwen3-4B"), "Qwen/Qwen3-4B")
check("empty", resolve_model_path(""), "")

# HF id 命中本地缓存 → 快照路径
os.environ["HF_HUB_CACHE"] = tmp
check("hf id with cache", resolve_model_path("Qwen/Qwen3-8B"), snap)
del os.environ["HF_HUB_CACHE"]

# ---- canonical key：表层 / 快照 / 符号链接归一 ----
check("canonical top==snap", canonical_model_key(top), canonical_model_key(snap))
link = os.path.join(tmp, "link-to-snap")
try:
    os.symlink(snap, link)
except OSError:
    link = None                     # Windows 无符号链接特权：跳过该项
if link is not None:
    check("canonical symlink", canonical_model_key(link), canonical_model_key(snap))

# ---- validate_rl 接入：表层目录写法可用，解析后的路径进 cfg ----
from request_probe import pin_env
pin_env()
from sro.config import Config

c = Config.load()
c.rl_mode = "rl_only"
c.rl_model_path = top
c.validate_rl()
check("validate_rl resolves", c.rl_model_path, snap)

# ---- 进程内引擎缓存：表层 + 快照混写共享一个引擎 ----
import types
built = []


class FakeLLM:
    def __init__(self, **kw):
        self.kw = kw
        built.append(self)


fake = types.ModuleType("vllm")
fake.LLM = FakeLLM
fake.SamplingParams = lambda **kw: kw
sys.modules["vllm"] = fake
import sro.vllm_engine as VE

VE.shutdown_engines()
c1 = VE.get_client(top, gpu_memory_utilization=0.45, max_model_len=None)
c2 = VE.get_client(snap, gpu_memory_utilization=0.45, max_model_len=None)
check("mixed writings one engine", len(built), 1)
check("same client", c1 is c2, True)
check("engine got snapshot path", built[0].kw["model"], snap)
VE.shutdown_engines()
del sys.modules["vllm"]

if FAILS:
    print(f"model path: {len(FAILS)} FAILED")
    for f in FAILS:
        print("  " + f)
    sys.exit(1)
print("model path: OK (cache resolution / canonical key / validate_rl / engine sharing)")
