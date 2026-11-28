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

# torch 系是否配套（真机上的第四个报错：operator torchvision::nms does not exist）
assert ec.build_tag("2.13.0+cu129") == "cu129" and ec.build_tag("2.14.0+cpu") == "cpu"
assert ec.build_tag("2.14.0") is None and ec.build_tag(None) is None
assert ec.install_cmd(550) == ec.INSTALL_CMD_OLD_DRIVER and ec.install_cmd(580) == ec.INSTALL_CMD_NEW_DRIVER
assert ec.INSTALL_CMD_OLD_DRIVER in ec.install_cmd(None) and ec.INSTALL_CMD_NEW_DRIVER in ec.install_cmd(None)

def fam(version, error=None):
    return {"version": version, "error": error}

t129 = torch_stub(version="2.13.0+cu129", cuda="12.9")
broken = ec.judge_torch_family(t129, {
    "torchvision": fam("0.29.0", "RuntimeError: operator torchvision::nms does not exist"),
    "torchaudio": fam("2.11.0+cu129")}, 550)
assert "does not work with torch 2.13.0+cu129" in text_of(broken, "FAIL") \
    and "together from one source" in text_of(broken, "FAIL"), broken
assert "OK" in levels(broken) and len(broken) == 2, broken

mixed = ec.judge_torch_family(t129, {
    "torchvision": fam("0.28.0"), "torchaudio": fam("2.11.0+cu129")}, 550)   # 构建标签对不上
assert "different builds" in text_of(mixed, "FAIL") and "OK" in levels(mixed), mixed

same = ec.judge_torch_family(t129, {
    "torchvision": fam("0.28.0+cu129"), "torchaudio": fam("2.11.0+cu129")}, 550)
assert levels(same) == ["OK", "OK"], same
same_default = ec.judge_torch_family(torch_stub(version="2.14.0", cuda="13.0"), {   # 都来自 PyPI 的默认构建，也算配套
    "torchvision": fam("0.29.0"), "torchaudio": fam("2.11.0")}, 580)
assert levels(same_default) == ["OK", "OK"], same_default
assert "not installed" in text_of(ec.judge_torch_family(
    t129, {"torchvision": fam(None), "torchaudio": fam(None)}, 550), "FAIL")

# vLLM：版本范围，以及在这台机器的驱动上装的是不是对的构建
# （vLLM 的默认构建是 CUDA 13：wheel 的依赖里带 nvidia-cutlass-dsl[cu13]）
assert levels(ec.judge_vllm(None, 550)) == ["FAIL"]
assert levels(ec.judge_vllm("0.10.0", 550)) == ["FAIL"]            # 低于代码支持的范围
v34 = ec.judge_vllm("0.34.0", 550)                                 # 驱动 550 上的默认（CUDA 13）构建
assert levels(v34) == ["FAIL"] and "will not run here" in text_of(v34, "FAIL") \
    and "requirements-rl-cu129.txt" in text_of(v34, "FAIL"), v34
v32_default = ec.judge_vllm("0.32.0", 550)                         # 0.32.0 的默认构建同样是 CUDA 13
assert levels(v32_default) == ["FAIL"] and "default build" in text_of(v32_default, "FAIL"), v32_default
assert levels(ec.judge_vllm("0.32.0+cu129", 550)) == ["OK"]         # 驱动 550 该用的那个 wheel
assert levels(ec.judge_vllm("0.30.0+cu129", 550)) == ["WARN"]       # 是 CUDA 12 变体，但不是预定的那个
assert levels(ec.judge_vllm("0.34.0", 580)) == ["OK"]
assert levels(ec.judge_vllm("0.34.0", None)) == ["OK"]              # 驱动未知：只看版本
assert levels(ec.judge_vllm("0.32.0+cu129", 580)) == ["WARN"]
cli = ec.judge_vllm("0.34.0", 580, cli_present=False)
assert levels(cli) == ["OK", "FAIL"] and "vllm.entrypoints.cli.main" in text_of(cli, "FAIL")

# torchcodec：vLLM 一被 import 就导入它（真机上的第五个报错：Could not load this
# library: .../torchcodec/libtorchcodec_image.so）。vLLM 只要求 torchcodec >= 0.14，
# 而 cu129 源里最新的是 0.16.0+cu129，pip 会改选 PyPI 上更高的 0.17.0（CUDA 13 构建）。
def tc(version, error=None):
    return {"version": version, "error": error}

load_err = ("RuntimeError: Could not load this library: /home/u/env/lib/python3.11/"
            "site-packages/torchcodec/libtorchcodec_image.so")
wrong_tc = ec.judge_torchcodec(t129, tc("0.17.0", load_err), 550)    # 真机上的样子
assert levels(wrong_tc) == ["FAIL"] and "torchcodec 0.17.0" in text_of(wrong_tc, "FAIL") \
    and "torch 2.13.0+cu129" in text_of(wrong_tc, "FAIL") \
    and "Could not load this library" in text_of(wrong_tc, "FAIL") \
    and 'torchcodec==0.16.0+cu129' in text_of(wrong_tc, "FAIL") \
    and "https://download.pytorch.org/whl/cu129" in text_of(wrong_tc, "FAIL"), wrong_tc
unprobed = ec.judge_torchcodec(t129, tc("0.17.0"), 550)             # 没拿到导入错误，光看构建标签也要报
assert levels(unprobed) == ["FAIL"] and 'torchcodec==0.16.0+cu129' in text_of(unprobed, "FAIL"), unprobed
assert levels(ec.judge_torchcodec(t129, tc("0.16.0+cu129"), 550)) == ["OK"]      # cu129 源里配套的那个
assert levels(ec.judge_torchcodec(t129, tc("0.16.0+cu129"), None)) == ["OK"]     # 驱动未知不影响

default_torch = torch_stub(version="2.14.0", cuda="13.0")
assert levels(ec.judge_torchcodec(default_torch, tc("0.17.0"), 580)) == ["OK"]    # 默认构建配默认构建
swapped = ec.judge_torchcodec(default_torch, tc("0.16.0+cu129"), 580)            # 反过来对不上
assert levels(swapped) == ["FAIL"] and "torchcodec==0.17.0" in text_of(swapped, "FAIL"), swapped

broken_tc = ec.judge_torchcodec(t129, tc("0.16.0+cu129", load_err), 550)        # 标签对得上但导入失败
assert levels(broken_tc) == ["FAIL"] and "torchcodec 0.16.0+cu129" in text_of(broken_tc, "FAIL") \
    and "Could not load this library" in text_of(broken_tc, "FAIL") \
    and 'torchcodec==0.16.0+cu129' in text_of(broken_tc, "FAIL"), broken_tc

missing_tc = ec.judge_torchcodec(t129, tc(None), 550)
assert levels(missing_tc) == ["FAIL"] and "torchcodec is not installed" in text_of(missing_tc, "FAIL") \
    and ec.INSTALL_CMD_OLD_DRIVER in text_of(missing_tc, "FAIL"), missing_tc
other_tag = ec.judge_torchcodec(torch_stub(version="2.13.0+cu128", cuda="12.8"), tc("0.17.0"), 550)
assert levels(other_tag) == ["FAIL"] and "different builds" in text_of(other_tag, "FAIL"), other_tag

# run_checks 只在装了 vLLM 时查 torchcodec（它是 vLLM 的依赖，不是 RL 模式自己的）；装了就一定查。
# 环境读取函数换成固定返回值，断言的是 run_checks 自己的输出。
import io, contextlib
def fake_env(vllm, torchcodec, err):
    table = {"torch": "2.13.0+cu129", "transformers": "5.19.0", "datasets": "4.0.0",
             "accelerate": "1.12.0", "peft": "0.18.0", "trl": "1.19.0", "vllm": vllm,
             "torchvision": "0.28.0+cu129", "torchaudio": "2.11.0+cu129", "torchcodec": torchcodec}
    saved = {k: getattr(ec, k) for k in ("package_version", "gpu_table", "torch_info",
                                         "torch_family_info", "torchcodec_import_error")}
    try:
        ec.package_version = table.get
        ec.gpu_table = lambda: ([], 550)
        ec.torch_info = lambda: t129
        ec.torch_family_info = lambda: {}
        ec.torchcodec_import_error = lambda: err
        with contextlib.redirect_stdout(io.StringIO()):
            return ec.run_checks(None, None)
    finally:
        for k, v in saved.items():
            setattr(ec, k, v)

def tc_findings(out):
    return [(lvl, t) for lvl, t in out if "torchcodec" in t]

bad_env = fake_env("0.32.0+cu129", "0.17.0", load_err)
assert len(tc_findings(bad_env)) == 1 and tc_findings(bad_env)[0][0] == "FAIL" \
    and "torchcodec 0.17.0" in tc_findings(bad_env)[0][1] \
    and 'torchcodec==0.16.0+cu129' in tc_findings(bad_env)[0][1], bad_env
good_env = fake_env("0.32.0+cu129", "0.16.0+cu129", None)
assert [lvl for lvl, _ in tc_findings(good_env)] == ["OK"] \
    and "matches torch 2.13.0+cu129 and imports" in tc_findings(good_env)[0][1], good_env
no_vllm = fake_env(None, None, "ModuleNotFoundError: No module named 'torchcodec'")
assert tc_findings(no_vllm) == [], no_vllm                                  # 没装 vLLM 时不查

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
