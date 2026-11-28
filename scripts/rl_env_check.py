# -*- coding: utf-8 -*-
"""RL 模式的环境自检：一条命令看出版本、显卡可见性和问题出在哪。

用法（在装了 RL 依赖的环境里、仓库根目录下）：
    python scripts/rl_env_check.py [--model-path P] [--port N]

全部检查只读：不训练、不起服务、不改任何文件。每项一行，以 [OK] / [WARN] /
[FAIL] 开头，后跟原因和改法；最后一行是 ENV OK 或 ENV PROBLEMS (n)，有问题
时退出码为 1。没装 RL 依赖的机器（如开发机）也能跑，把缺的逐项报出来。

脚本不 import sro（自检不该因为被检的包出问题而跑不起来），版本常量与
sro/rl/trainer.py 保持一致。
"""
from __future__ import annotations

import argparse
import os
import platform
import socket
import subprocess
import sys
from importlib import metadata, util
from typing import Optional

# 代码对照的版本（与 sro/rl/trainer.py 一致）
TRL_TESTED_VERSION = "1.19.0"
TRL_MIN_VERSION = "0.26.0"
VLLM_TESTED_VERSION = "0.34.0"
VLLM_MIN_VERSION = "0.23.0"
VLLM_MAX_VERSION = "0.35.0"          # 不含
PEFT_MIN_VERSION = "0.18.0"

INSTALL_CMD = ("pip install -r requirements.txt -r requirements-rl.txt "
               "--extra-index-url https://download.pytorch.org/whl/cu129")

# RL 模式必需的包
PACKAGES = ("torch", "transformers", "datasets", "accelerate", "peft", "trl", "vllm")


def version_tuple(version) -> tuple:
    """把 '0.23.1' / '1.19.0.dev4' 这样的版本号变成整数元组（取前三段）。"""
    digits, cur = [], ""
    for ch in str(version) + ".":
        if ch.isdigit():
            cur += ch
        elif cur:
            digits.append(int(cur))
            cur = ""
    return tuple(digits[:3])


def package_version(name: str) -> Optional[str]:
    """已安装版本号（读包元数据，不 import 包）；没装返回 None。"""
    try:
        return metadata.version(name)
    except Exception:
        return None


def required_driver_major(cuda_major: int) -> Optional[int]:
    """某个 CUDA 大版本要求的最低 NVIDIA 驱动大版本。

    CUDA 12.x 的程序靠小版本兼容性能跑在驱动 525 及以上；CUDA 13.x 要 580 及以上。
    """
    if cuda_major == 12:
        return 525
    if cuda_major >= 13:
        return 580
    return None


def gpu_table() -> tuple:
    """用 nvidia-smi 读显卡和驱动。返回 (行列表, 驱动大版本号或 None)；读不到时行列表为空。"""
    rows = []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True).stdout
    except Exception:
        return rows, None
    driver_major = None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            rows.append(parts[:5])
            major = parts[4].split(".")[0]
            if major.isdigit():
                driver_major = int(major)
    return rows, driver_major


def torch_info() -> dict:
    """导入 torch 并读版本、CUDA 构建版本、显卡可见性。导入失败时记 error。"""
    info = {"version": None, "cuda": None, "available": False, "device_count": 0,
            "devices": [], "bf16": False, "error": None,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import torch
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
        return info
    info["version"] = torch.__version__
    info["cuda"] = torch.version.cuda
    try:
        info["available"] = bool(torch.cuda.is_available())
        info["device_count"] = torch.cuda.device_count()
        if info["available"]:
            info["devices"] = [torch.cuda.get_device_name(i)
                               for i in range(info["device_count"])]
            info["bf16"] = bool(torch.cuda.is_bf16_supported())
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def judge_torch(info: dict, driver_major: Optional[int]) -> list:
    """根据 torch_info() 的结果和驱动版本给出 (级别, 说明) 列表。纯函数。

    级别是 OK / FAIL。看不到显卡时按最可能的原因逐个对号：
    纯 CPU 构建 → CUDA 大版本比驱动新 → CUDA_VISIBLE_DEVICES 为空 → 其他。
    """
    findings = []
    version, cuda = info.get("version"), info.get("cuda")
    if version is None:
        return [("FAIL", f"torch cannot be imported ({info.get('error')}). "
                         f"Install with: {INSTALL_CMD}")]
    visible = info.get("CUDA_VISIBLE_DEVICES")
    if cuda is None:
        return [("FAIL", f"torch {version} is a CPU-only build (torch.version.cuda is "
                         f"None). Install a CUDA build: {INSTALL_CMD}")]
    major = int(str(cuda).split(".")[0])
    need = required_driver_major(major)
    if not info.get("available"):
        if need is not None and driver_major is not None and driver_major < need:
            findings.append((
                "FAIL", f"torch {version} is built for CUDA {cuda}, which needs NVIDIA "
                        f"driver >= {need}; this machine has driver {driver_major}.x. "
                        f"Install the CUDA 12.9 build: {INSTALL_CMD}"))
        elif visible is not None and visible.strip() == "":
            findings.append((
                "FAIL", "CUDA_VISIBLE_DEVICES is set to an empty string, so no GPU is "
                        "visible. Unset it, or set it to an existing GPU index such as "
                        "CUDA_VISIBLE_DEVICES=0"))
        else:
            findings.append((
                "FAIL", f"torch {version} (CUDA {cuda}) sees no GPU. Run `nvidia-smi` in "
                        f"this shell and as this user; check that CUDA_VISIBLE_DEVICES="
                        f"{visible!r} points at existing GPU indices"))
    else:
        if not info.get("bf16"):
            findings.append(("FAIL", "the visible GPU(s) do not support bf16, which the "
                                     "RL mode requires"))
        else:
            names = ", ".join(info.get("devices") or [])
            findings.append(("OK", f"torch {version} (CUDA {cuda}) sees "
                                   f"{info.get('device_count')} GPU(s): {names}; bf16 supported"))
        if need is not None and driver_major is not None and driver_major < need:
            findings.append((
                "WARN", f"driver {driver_major}.x is below what CUDA {cuda} normally "
                        f"needs (>= {need}); it works here, but expect kernel errors on "
                        f"some operations"))
        if visible:
            findings.append(("OK", f"CUDA_VISIBLE_DEVICES={visible!r}"))
    return findings


def check_port(port: int) -> str:
    """端口状态：free / in use / unknown。

    本机回环上没人监听时，Linux 立刻拒绝连接，Windows 则是等到超时才报错，
    所以拒绝和超时都算空闲。
    """
    try:
        conn = socket.create_connection(("127.0.0.1", port), timeout=1.0)
    except (ConnectionRefusedError, socket.timeout):
        return "free"
    except OSError:
        return "unknown"
    conn.close()
    return "in use"


def is_hf_id(path: str) -> bool:
    """是不是 '组织/模型' 形式的 HuggingFace id（不是以斜杠开头的本地路径）。"""
    import re
    return re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", path) is not None


def judge_model_path(path: str) -> list:
    """模型路径检查：本地目录要存在、含 config.json、路径里含 qwen；HF id 离线不查。"""
    findings = []
    if os.path.isdir(path):
        if not os.path.isfile(os.path.join(path, "config.json")):
            findings.append(("FAIL", f"model path {path} has no config.json; it does not "
                                     f"look like a weight directory"))
        elif "qwen" not in path.lower() and "qwq" not in path.lower():
            findings.append(("FAIL", f"model path {path} does not contain 'qwen'; the RL "
                                     f"mode only supports Qwen models"))
        else:
            findings.append(("OK", f"model path {path} is a weight directory"))
    elif is_hf_id(path):
        findings.append(("WARN", f"{path} looks like a HuggingFace id; it is not checked "
                                 f"here. It must resolve on this machine (cache or network)"))
    else:
        findings.append(("FAIL", f"model path {path} does not exist"))
    return findings


def run_checks(model_path: Optional[str], port: Optional[int]) -> list:
    """跑全部检查，返回 (级别, 说明) 列表。"""
    findings = []
    py = sys.version_info
    if py < (3, 11):
        findings.append(("FAIL", f"Python {platform.python_version()}; the RL mode "
                                 f"needs >= 3.11"))
    else:
        findings.append(("OK", f"Python {platform.python_version()}"))

    versions = {name: package_version(name) for name in PACKAGES}
    missing = [n for n, v in versions.items() if v is None]
    if missing:
        findings.append(("FAIL", f"packages not installed: {', '.join(missing)}. "
                                 f"Install with: {INSTALL_CMD}"))
    for name in ("transformers", "datasets", "accelerate"):
        if versions[name]:
            findings.append(("OK", f"{name} {versions[name]}"))

    rows, driver_major = gpu_table()
    findings.extend(judge_torch(torch_info(), driver_major))

    trl = versions["trl"]
    if trl:
        if version_tuple(trl) < version_tuple(TRL_MIN_VERSION):
            findings.append(("FAIL", f"trl {trl} is too old: the code needs trl >= "
                                     f"{TRL_MIN_VERSION}. Install with: {INSTALL_CMD}"))
        elif trl != TRL_TESTED_VERSION:
            findings.append(("WARN", f"trl {trl}: this code was written against "
                                     f"{TRL_TESTED_VERSION} and has not been tested with "
                                     f"{trl}"))
        else:
            findings.append(("OK", f"trl {trl}"))
    vllm = versions["vllm"]
    if vllm:
        if not (version_tuple(VLLM_MIN_VERSION) <= version_tuple(vllm)
                < version_tuple(VLLM_MAX_VERSION)):
            findings.append(("FAIL", f"vllm {vllm}: the code needs vllm >= "
                                     f"{VLLM_MIN_VERSION} and < {VLLM_MAX_VERSION}. "
                                     f"Install with: {INSTALL_CMD}"))
        elif vllm != VLLM_TESTED_VERSION:
            findings.append(("WARN", f"vllm {vllm}: this code was written against "
                                     f"{VLLM_TESTED_VERSION} and has not been tested with "
                                     f"{vllm}"))
        else:
            findings.append(("OK", f"vllm {vllm}"))
        try:
            present = util.find_spec("vllm.entrypoints.cli.main") is not None
        except Exception:
            present = False
        if not present:
            findings.append(("FAIL", "this vllm has no module vllm.entrypoints.cli.main; "
                                     "the evaluation server is started through "
                                     "`python -m vllm.entrypoints.cli.main serve`"))
    peft = versions["peft"]
    if peft and version_tuple(peft) < version_tuple(PEFT_MIN_VERSION):
        findings.append(("FAIL", f"peft {peft}: the code needs peft >= {PEFT_MIN_VERSION}"))

    if model_path:
        findings.extend(judge_model_path(model_path))
    if port is not None:
        state = check_port(port)
        if state == "in use":
            findings.append(("FAIL", f"port {port} is already in use: the evaluation "
                                     f"server cannot start there. Stop what listens on it, "
                                     f"or pass --rl-port with a free port"))
        elif state == "unknown":
            findings.append(("WARN", f"port {port}: could not tell whether it is free"))
        else:
            findings.append(("OK", f"port {port} is free"))

    if rows:
        print(f"GPUs (nvidia-smi): {len(rows)} device(s), driver {rows[0][4]}")
        for idx, name, used, total, _drv in rows:
            print(f"  GPU {idx}: {name}, {used} / {total} MiB used")
    else:
        print("GPUs (nvidia-smi): not available in this shell")
    return findings


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check whether this environment can run SRO's RL mode "
                    "(read-only: no training, no server).")
    parser.add_argument("--model-path", default=None,
                        help="value you intend to pass as --rl-model-path")
    parser.add_argument("--port", type=int, default=8000,
                        help="port the evaluation vllm serve will use (default: 8000)")
    args = parser.parse_args(argv)

    findings = run_checks(args.model_path, args.port)
    for level, text in findings:
        print(f"[{level}] {text}")
    failed = sum(1 for level, _ in findings if level == "FAIL")
    warned = sum(1 for level, _ in findings if level == "WARN")
    if failed:
        print(f"ENV PROBLEMS ({failed} failed, {warned} warned)")
        return 1
    print(f"ENV OK ({warned} warned)")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "buffer"):      # Windows 控制台默认编码可能不是 UTF-8
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.exit(main())
