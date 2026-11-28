# -*- coding: utf-8 -*-
"""RL 模式的环境自检：一条命令看出版本、显卡可见性和问题出在哪。

用法（在装了 RL 依赖的环境里、仓库根目录下）：
    python scripts/rl_env_check.py [--model-path P] [--port N]

全部检查只读：不训练、不起服务、不改任何文件。每项一行，以 [OK] / [WARN] /
[FAIL] 开头，后跟原因和改法；最后一行是 ENV OK 或 ENV PROBLEMS (n)，有问题
时退出码为 1。没装 RL 依赖的机器（如开发机）也能跑，把缺的逐项报出来。

脚本不 import sro（自检不该因为被检的包出问题而跑不起来）。

两张依赖表，按 NVIDIA 驱动选：
- 驱动 >= 580：requirements-rl.txt（vLLM 0.34.0，CUDA 13 构建）。
- 驱动 < 580：requirements-rl-cu129.txt（vLLM 0.32.0+cu129，CUDA 12.9 构建）。
  vLLM 的默认构建是 CUDA 13（wheel 的依赖里带 nvidia-cutlass-dsl[cu13]），CUDA 13
  的程序要驱动 580 及以上；能用的只有标了 +cu129 的变体，最新的是 0.32.0+cu129
  （vLLM 0.33 起要求的 torch 2.14.0 只发布了 CUDA 12.6 和 13.0 两种构建）。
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

# 代码对照的版本（TRL 的两个与 sro/rl/trainer.py 一致）
TRL_TESTED_VERSION = "1.19.0"
TRL_MIN_VERSION = "0.26.0"
VLLM_TESTED_VERSION = "0.34.0"         # 代码对照的版本，CUDA 13 构建
VLLM_CUDA129_VERSION = "0.32.0"        # 驱动低于 580 的机器能装出的最新配套版本
VLLM_MIN_VERSION = "0.23.0"
VLLM_MAX_VERSION = "0.35.0"            # 不含
PEFT_MIN_VERSION = "0.18.0"
DRIVER_FOR_CUDA13 = 580
# torchcodec：vLLM 一被 import 就导入它。vLLM 对它的要求是 torchcodec >= 0.14（没有
# 上限），pip 在 PyPI 和 cu129 源之间取版本号最高的：PyPI 上是 0.17.0，cu129 源里
# 最新的是 0.16.0+cu129（2026-11-28 核对），所以老驱动上必须显式钉住。
TORCHCODEC_CUDA129_VERSION = "0.16.0+cu129"     # 配 torch 2.13.0+cu129
TORCHCODEC_DEFAULT_VERSION = "0.17.0"           # PyPI 的默认构建，配 PyPI 上的默认 torch

INSTALL_CMD_NEW_DRIVER = "pip install -r requirements.txt -r requirements-rl.txt"
INSTALL_CMD_OLD_DRIVER = "pip install -r requirements.txt -r requirements-rl-cu129.txt"

# RL 模式必需的包（torch 系的 torchvision / torchaudio / torchcodec 另有一致性检查）
PACKAGES = ("torch", "transformers", "datasets", "accelerate", "peft", "trl", "vllm")
TORCH_FAMILY = ("torchvision", "torchaudio")


def version_tuple(version) -> tuple:
    """把 '0.23.1' / '1.19.0.dev4' / '0.32.0+cu129' 变成整数元组（取前三段）。"""
    digits, cur = [], ""
    for ch in str(version) + ".":
        if ch.isdigit():
            cur += ch
        elif cur:
            digits.append(int(cur))
            cur = ""
    return tuple(digits[:3])


def build_tag(version) -> Optional[str]:
    """版本号里的构建标签：'2.13.0+cu129' → 'cu129'，'2.14.0+cpu' → 'cpu'；
    没有标签（PyPI 上的默认构建）返回 None。"""
    text = str(version or "")
    return text.split("+", 1)[1] if "+" in text else None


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
        return DRIVER_FOR_CUDA13
    return None


def install_cmd(driver_major: Optional[int]) -> str:
    """按驱动版本给出该用的安装命令；驱动未知时两种都列。"""
    if driver_major is None:
        return (f"{INSTALL_CMD_NEW_DRIVER} (driver >= {DRIVER_FOR_CUDA13}) or "
                f"{INSTALL_CMD_OLD_DRIVER} (older drivers)")
    if driver_major < DRIVER_FOR_CUDA13:
        return INSTALL_CMD_OLD_DRIVER
    return INSTALL_CMD_NEW_DRIVER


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


def torch_family_info() -> dict:
    """导入 torchvision / torchaudio，记下版本和导入错误。

    torchvision 导入后再访问 torch.ops.torchvision.nms：它和 torch 不配套时，
    这里抛的就是真机上见到的 "operator torchvision::nms does not exist"。
    """
    out = {}
    for name in TORCH_FAMILY:
        item = {"version": None, "error": None}
        try:
            mod = __import__(name)
            item["version"] = getattr(mod, "__version__", None)
            if name == "torchvision":
                import torch
                torch.ops.torchvision.nms
        except Exception as e:
            item["error"] = f"{type(e).__name__}: {e}"
        out[name] = item
    return out


def torchcodec_import_error() -> Optional[str]:
    """导入 vLLM 用到的 torchcodec 入口，出错时返回错误文本。

    导入 torchcodec 时它会加载自己的 libtorchcodec_image.so；与 torch 不配套时，
    这里抛的就是真机上见到的 "Could not load this library: .../torchcodec/
    libtorchcodec_image.so"。
    """
    try:
        from torchcodec.decoders import ImageDecoder  # noqa: F401
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None


def judge_torch(info: dict, driver_major: Optional[int]) -> list:
    """根据 torch_info() 的结果和驱动版本给出 (级别, 说明) 列表。纯函数。

    级别是 OK / FAIL。看不到显卡时按最可能的原因逐个对号：
    纯 CPU 构建 → CUDA 大版本比驱动新 → CUDA_VISIBLE_DEVICES 为空 → 其他。
    """
    findings = []
    version, cuda = info.get("version"), info.get("cuda")
    if version is None:
        return [("FAIL", f"torch cannot be imported ({info.get('error')}). "
                         f"Install with: {install_cmd(driver_major)}")]
    visible = info.get("CUDA_VISIBLE_DEVICES")
    if cuda is None:
        return [("FAIL", f"torch {version} is a CPU-only build (torch.version.cuda is "
                         f"None). Install a CUDA build: {install_cmd(driver_major)}")]
    major = int(str(cuda).split(".")[0])
    need = required_driver_major(major)
    if not info.get("available"):
        if need is not None and driver_major is not None and driver_major < need:
            findings.append((
                "FAIL", f"torch {version} is built for CUDA {cuda}, which needs NVIDIA "
                        f"driver >= {need}; this machine has driver {driver_major}.x. "
                        f"Install a CUDA 12 build instead: {install_cmd(driver_major)}"))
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


def judge_torch_family(torch: dict, family: dict, driver_major: Optional[int]) -> list:
    """torchvision / torchaudio 是否与 torch 配套。纯函数。

    两处要对上：能导入（否则报 "operator torchvision::nms does not exist"），
    构建标签与 torch 相同（都来自 PyPI 的默认构建，或都带同一个 +cuXXX）。
    """
    findings = []
    torch_version = torch.get("version") or ""
    torch_tag = build_tag(torch_version)
    for name in TORCH_FAMILY:
        item = family.get(name) or {}
        version = item.get("version")
        if item.get("error"):
            findings.append((
                "FAIL", f"{name} {version or ''} does not work with torch {torch_version} "
                        f"({item['error']}). Reinstall torch, torchvision and torchaudio "
                        f"together from one source: {install_cmd(driver_major)}"))
        elif version is None:
            findings.append(("FAIL", f"{name} is not installed; vLLM needs it. Install "
                                     f"with: {install_cmd(driver_major)}"))
        elif build_tag(version) != torch_tag:
            findings.append((
                "FAIL", f"{name} {version} and torch {torch_version} come from different "
                        f"builds (the part after '+' must match). Reinstall torch, "
                        f"torchvision and torchaudio together from one source: "
                        f"{install_cmd(driver_major)}"))
        else:
            findings.append(("OK", f"{name} {version} matches torch {torch_version}"))
    return findings


def torchcodec_fix(torch_tag: Optional[str]) -> Optional[str]:
    """让 torchcodec 与 torch 的构建配套的命令；不是两张依赖表装出来的构建时返回 None。"""
    if torch_tag == "cu129":
        return (f"pip install --no-deps --force-reinstall "
                f"--index-url https://download.pytorch.org/whl/cu129 "
                f'"torchcodec=={TORCHCODEC_CUDA129_VERSION}"')
    if torch_tag is None:
        return (f'pip install --no-deps --force-reinstall "torchcodec=='
                f'{TORCHCODEC_DEFAULT_VERSION}"')
    return None


def judge_torchcodec(torch: dict, item: dict, driver_major: Optional[int]) -> list:
    """torchcodec 装了没、能否导入、是否与 torch 配套。纯函数。

    vLLM 一被 import 就导入 torchcodec，所以它有问题时 `import trl.trainer.grpo_trainer`
    直接失败，报 "Could not load this library: .../torchcodec/libtorchcodec_image.so"
    （真机上的第五个报错）。vLLM 对它的要求没有上限，pip 会越过 cu129 源里较低的
    0.16.0+cu129，选 PyPI 上更高的 0.17.0，那是 CUDA 13 构建。
    """
    torch_version = torch.get("version") or ""
    torch_tag = build_tag(torch_version)
    version, error = item.get("version"), item.get("error")
    if version is None:
        return [("FAIL", "torchcodec is not installed; vLLM imports it as soon as vLLM is "
                         "imported, so nothing that imports vLLM or trl will start. "
                         f"Install with: {install_cmd(driver_major)}")]
    detail = f" ({error})" if error else ""
    if build_tag(version) != torch_tag:
        fix = torchcodec_fix(torch_tag)
        how = (f"Install the build that matches torch: {fix}" if fix else
               "Reinstall torchcodec from the index torch was installed from")
        return [(
            "FAIL", f"torchcodec {version} does not work with torch {torch_version}{detail}: "
                    f"they come from different builds (the part after '+' must match; the "
                    f"build without one is the default CUDA 13 build). vLLM imports "
                    f"torchcodec as soon as it is imported, so nothing that imports vLLM "
                    f"or trl will start. {how}")]
    if error:
        return [(
            "FAIL", f"torchcodec {version} matches torch {torch_version} but cannot be "
                    f"imported ({error}). vLLM imports torchcodec as soon as it is imported, "
                    f"so nothing that imports vLLM or trl will start. Reinstall it: "
                    f"{torchcodec_fix(torch_tag) or install_cmd(driver_major)}")]
    return [("OK", f"torchcodec {version} matches torch {torch_version} and imports")]


def judge_vllm(version: Optional[str], driver_major: Optional[int],
                cli_present: Optional[bool] = None) -> list:
    """vLLM 的版本是否在代码支持的范围内，并且在这台机器的驱动上装对了构建。纯函数。"""
    if not version:
        return [("FAIL", f"vllm is not installed. Install with: {install_cmd(driver_major)}")]
    findings = []
    public = version.split("+", 1)[0]
    if not (version_tuple(VLLM_MIN_VERSION) <= version_tuple(version)
            < version_tuple(VLLM_MAX_VERSION)):
        findings.append(("FAIL", f"vllm {version}: the code needs vllm >= {VLLM_MIN_VERSION} "
                                 f"and < {VLLM_MAX_VERSION}. Install with: "
                                 f"{install_cmd(driver_major)}"))
        return findings
    if driver_major is not None and driver_major < DRIVER_FOR_CUDA13:
        if "+cu12" not in version:
            # vLLM 的默认构建（不带 +cuXXX 后缀）是 CUDA 13，wheel 的依赖里带
            # nvidia-cutlass-dsl[cu13]（2026-11-28 读 0.32.0 / 0.34.0 的 wheel 核对）
            why = ("it pins torch 2.14.0, which is published for CUDA 12.6 and 13.0 "
                   "only, and vLLM publishes no +cu129 variant of it"
                   if version_tuple(version) >= version_tuple("0.33.0") else
                   "the default build is CUDA 13")
            findings.append((
                "FAIL", f"vllm {version} is the default build and will not run here: {why}, "
                        f"and CUDA 13 needs NVIDIA driver >= {DRIVER_FOR_CUDA13}; this "
                        f"machine has driver {driver_major}.x. Install the CUDA 12.9 "
                        f"variant instead (vLLM {VLLM_CUDA129_VERSION}+cu129): "
                        f"{INSTALL_CMD_OLD_DRIVER}"))
        elif public != VLLM_CUDA129_VERSION:
            findings.append((
                "WARN", f"vllm {version}: this code was written against {VLLM_TESTED_VERSION}; "
                        f"on this driver the intended version is {VLLM_CUDA129_VERSION}+cu129 "
                        f"(see requirements-rl-cu129.txt)"))
        else:
            findings.append((
                "OK", f"vllm {version} (the CUDA 12.9 variant for drivers below "
                      f"{DRIVER_FOR_CUDA13}; its serve CLI and /tokenize interface were "
                      f"checked against its source, a training run on it has not been done)"))
    elif version != VLLM_TESTED_VERSION:
        findings.append(("WARN", f"vllm {version}: this code was written against "
                                 f"{VLLM_TESTED_VERSION} and has not been tested with {version}"))
    else:
        findings.append(("OK", f"vllm {version}"))
    if cli_present is False:
        findings.append(("FAIL", "this vllm has no module vllm.entrypoints.cli.main; the "
                                 "evaluation server is started through "
                                 "`python -m vllm.entrypoints.cli.main serve`"))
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
    if sys.version_info < (3, 11):
        findings.append(("FAIL", f"Python {platform.python_version()}; the RL mode needs "
                                 f">= 3.11"))
    else:
        findings.append(("OK", f"Python {platform.python_version()}"))

    versions = {name: package_version(name) for name in PACKAGES + TORCH_FAMILY}
    missing = [n for n in PACKAGES if versions[n] is None]
    if missing:
        # 驱动版本决定装哪一份依赖表，所以先读一次显卡
        _, driver_major = gpu_table()
        findings.append(("FAIL", f"packages not installed: {', '.join(missing)}. "
                                 f"Install with: {install_cmd(driver_major)}"))
    for name in ("transformers", "datasets", "accelerate"):
        if versions[name]:
            findings.append(("OK", f"{name} {versions[name]}"))

    rows, driver_major = gpu_table()
    torch = torch_info()
    findings.extend(judge_torch(torch, driver_major))
    if torch["version"] is not None:
        findings.extend(judge_torch_family(torch, torch_family_info(), driver_major))
        if versions["vllm"]:                      # torchcodec 是 vLLM 的依赖，不是 RL 模式自己的
            findings.extend(judge_torchcodec(torch, {
                "version": package_version("torchcodec"),
                "error": torchcodec_import_error()}, driver_major))

    trl = versions["trl"]
    if trl:
        if version_tuple(trl) < version_tuple(TRL_MIN_VERSION):
            findings.append(("FAIL", f"trl {trl} is too old: the code needs trl >= "
                                     f"{TRL_MIN_VERSION}. Install with: "
                                     f"{install_cmd(driver_major)}"))
        elif trl != TRL_TESTED_VERSION:
            findings.append(("WARN", f"trl {trl}: this code was written against "
                                     f"{TRL_TESTED_VERSION} and has not been tested with {trl}"))
        else:
            findings.append(("OK", f"trl {trl}"))

    cli_present = None
    if versions["vllm"]:
        try:
            cli_present = util.find_spec("vllm.entrypoints.cli.main") is not None
        except Exception:
            cli_present = False
    findings.extend(judge_vllm(versions["vllm"], driver_major, cli_present))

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
