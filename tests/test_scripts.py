# -*- coding: utf-8 -*-
"""scripts/ 下独立小工具的本地测试。

任务 10 Step 1：collect_results.py 的汇总测试。构造 off 与 rl_only
两个伪 run 目录，验证 collect_rows 的行结构、off 行的顶层字段回填、
rl 行的 rl 块解析（允许残缺），以及 render_markdown 的表格输出。

任务 11 Step 1：check_prompt_parity.py 只本地测纯 Python 的 compare
（两个真机模式需要 GPU / vLLM / transformers，只能读代码确认）。
在仓库根目录运行。
"""
import importlib.util, sys, os, json, tempfile
sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join("scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

tmp = tempfile.mkdtemp()
def write_run(name, summary):
    os.makedirs(os.path.join(tmp, name))
    with open(os.path.join(tmp, name, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f)

write_run("sro_only", {"dataset": "gsm8k", "evo_mode": "gepa", "val_accuracy": 0.70,
                       "initial_prompt": {"accuracy": 0.60},
                       "no_pattern_rerun": {"accuracy": 0.69}})
write_run("rl_only", {"dataset": "gsm8k", "evo_mode": "gepa", "val_accuracy": 0.73,
                      "initial_prompt": {"accuracy": 0.60},
                      "rl": {"mode": "rl_only", "samples": {"sro": 0}, "budget": {"rollouts": 1280},
                             "accuracy": {"initial": 0.60, "standard": 0.73,
                                          "strategy_only": 0.72, "empty_strategy": 0.68}}})
cr = load("collect_results")
rows = cr.collect_rows([os.path.join(tmp, "sro_only"), os.path.join(tmp, "rl_only")])
assert rows[0]["rl_mode"] == "off" and rows[0]["sro_samples"] is None and rows[0]["rl_samples"] is None
assert rows[0]["accuracy"] == {"initial": 0.60, "standard": 0.70, "strategy_only": 0.69, "empty_strategy": None}
assert rows[1]["rl_mode"] == "rl_only" and rows[1]["rl_samples"] == 1280
assert rows[1]["accuracy"]["empty_strategy"] == 0.68
table = cr.render_markdown(rows)
assert "| sro_only |" in table and "| rl_only |" in table and "0.73" in table and "—" in table
print("collect_results: OK")

# ---- 任务 11 Step 1：check_prompt_parity.compare（纯 Python，本地可测）----
cp = load("check_prompt_parity")
assert cp.compare([[1, 2], [3, 4], [5]], [[1, 2], [3, 5], [5]]) == [1]
assert cp.compare([], []) == []
assert cp.compare([[1]], []) == [0]
assert cp.compare([[1, 2]], [[1]]) == [0]
print("check_prompt_parity: OK")

# ---- 环境自检脚本 rl_env_check：判定逻辑是纯函数，用假数据测各种真机情形 ----
import socket
ec = load("rl_env_check")
assert ec.version_tuple("0.23.1") == (0, 23, 1) and ec.version_tuple("1.19.0.dev4") == (1, 19, 0)
assert ec.required_driver_major(12) == 525 and ec.required_driver_major(13) == 580
assert ec.required_driver_major(11) is None

def torch_stub(**over):
    base = {"version": "2.14.0+cu129", "cuda": "12.9", "available": True, "device_count": 2,
            "devices": ["NVIDIA A800", "NVIDIA A800"], "bf16": True, "error": None,
            "CUDA_VISIBLE_DEVICES": "0"}
    base.update(over)
    return base

def levels(items):
    return [lvl for lvl, _ in items]

def text_of(items, level):
    return " ".join(t for lvl, t in items if lvl == level)

ok = ec.judge_torch(torch_stub(), 550)                 # 真机应有的样子：CUDA 12.9 + 驱动 550
assert "FAIL" not in levels(ok) and "OK" in levels(ok), ok

bad = ec.judge_torch(torch_stub(version="2.14.0+cu130", cuda="13.0", available=False,
                                device_count=0, devices=[]), 550)   # 装成 CUDA 13 构建
assert levels(bad) == ["FAIL"] and "driver >= 580" in text_of(bad, "FAIL") \
    and "cu129" in text_of(bad, "FAIL"), bad

empty = ec.judge_torch(torch_stub(available=False, device_count=0, devices=[],
                                  CUDA_VISIBLE_DEVICES=""), 550)
assert "CUDA_VISIBLE_DEVICES is set to an empty string" in text_of(empty, "FAIL"), empty

blind = ec.judge_torch(torch_stub(available=False, device_count=0, devices=[]), 550)
assert "sees no GPU" in text_of(blind, "FAIL") and "nvidia-smi" in text_of(blind, "FAIL"), blind

cpu_build = ec.judge_torch(torch_stub(version="2.14.0+cpu", cuda=None, available=False), 550)
assert "CPU-only build" in text_of(cpu_build, "FAIL"), cpu_build

no_torch = ec.judge_torch({"version": None, "cuda": None, "available": False, "device_count": 0,
                           "devices": [], "bf16": False, "error": "ModuleNotFoundError",
                           "CUDA_VISIBLE_DEVICES": None}, 550)
assert "cannot be imported" in text_of(no_torch, "FAIL"), no_torch

no_bf16 = ec.judge_torch(torch_stub(bf16=False), 550)
assert "do not support bf16" in text_of(no_bf16, "FAIL"), no_bf16

old_driver = ec.judge_torch(torch_stub(), 520)         # CUDA 12 跑在 525 以下的驱动上
assert "WARN" in levels(old_driver), old_driver

# 端口：没人监听是 free，有人监听是 in use
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.bind(("127.0.0.1", 0))
srv.listen(1)
busy_port = srv.getsockname()[1]
try:
    assert ec.check_port(busy_port) == "in use"
finally:
    srv.close()
probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
probe.bind(("127.0.0.1", 0))
free_port = probe.getsockname()[1]
probe.close()
assert ec.check_port(free_port) in ("free", "unknown")    # Windows 上可能等超时

# 模型路径
import tempfile as _tf
root = _tf.mkdtemp()
qdir = os.path.join(root, "Qwen3-1.7B")
os.makedirs(qdir)
assert "no config.json" in text_of(ec.judge_model_path(qdir), "FAIL")
open(os.path.join(qdir, "config.json"), "w", encoding="utf-8").write("{}")
assert levels(ec.judge_model_path(qdir)) == ["OK"]
assert levels(ec.judge_model_path("Qwen/Qwen3-1.7B")) == ["WARN"]      # HF id，离线不查
assert levels(ec.judge_model_path("/no/such/Qwen3-1.7B")) == ["FAIL"]  # 本地路径不存在
assert ec.is_hf_id("Qwen/Qwen3-1.7B") and not ec.is_hf_id("/home/user/models--Qwen--Qwen3-1.7B")
print("rl_env_check: OK")
