# -*- coding: utf-8 -*-
"""模型路径归一化：把 HF 缓存的表层目录解析到快照目录。

HuggingFace 缓存布局（见 26.12.1-reps/hf_model_cache_tree.md）：

    models--Qwen--Qwen3-8B/          ← 表层：没有 config.json，加载器不认
    ├── refs/main                    ← 文本文件，内容是当前 commit hash
    └── snapshots/<commit-hash>/     ← config.json 与权重分片（符号链接）在这层

from_pretrained / vLLM 对本地路径要求目录里直接有 config.json，所以
写表层目录会失败。resolve_model_path 在路径是表层缓存目录时读
refs/main 解析到 snapshots/<hash>/；其余输入原样返回：

  - HF id（Qwen/Qwen3-8B）：交给 transformers/vLLM 自己走缓存解析；
  - 已是快照目录或普通权重目录：原样；
  - 不存在的路径：原样（可能是 HF id，下载/报错交给加载器）。

表层目录没有 refs/main 时：恰有一个快照就用它，多个则报错要求显式
指定（不猜）。解析结果带 os.path.realpath，符号链接归一，供进程内
引擎的"同模型共享"判定用（HF id 与快照路径混写也能认出同一份权重，
见 canonical_model_key）。

模块级导入只有标准库。
"""
from __future__ import annotations

import os


def resolve_model_path(path: str) -> str:
    """把 HF 缓存表层目录解析到快照目录；其余输入原样返回。

    判定表层目录的依据：目录存在、名为 models--*、含 snapshots/ 子目录、
    且自身没有 config.json（有 config.json 的普通权重目录不动）。
    """
    if not path:
        return path
    expanded = os.path.expanduser(path)
    if os.path.isdir(expanded):
        return _resolve_local(expanded)
    # 本地不存在：可能是 HF id（Qwen/Qwen3-8B）。按默认缓存布局找
    # models--org--name，命中且完整（refs/main + 快照）才替换成本地
    # 快照路径——离线可用，且进程内引擎的共享判定拿到的是真实路径。
    # 缓存不存在或不完整时原样返回，下载/报错交给加载器。
    if "/" in path and not os.path.isabs(path):
        cache_root = os.environ.get(
            "HF_HUB_CACHE",
            os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                         "hub"))
        candidate = os.path.join(cache_root, "models--" + path.replace("/", "--"))
        if os.path.isdir(candidate):
            try:
                return _resolve_local(candidate)
            except ValueError:
                return path               # 缓存不完整：不替换，交给加载器
    return path


def _resolve_local(expanded: str) -> str:
    """本地目录的解析：表层缓存目录 → 快照目录；其余原样。"""
    path = expanded
    if not os.path.basename(os.path.normpath(expanded)).startswith("models--"):
        return path
    snapshots = os.path.join(expanded, "snapshots")
    if not os.path.isdir(snapshots) or os.path.exists(os.path.join(expanded, "config.json")):
        return path
    refs_main = os.path.join(expanded, "refs", "main")
    if os.path.isfile(refs_main):
        with open(refs_main, encoding="utf-8") as f:
            commit = f.read().strip()
        target = os.path.join(snapshots, commit)
        if not os.path.isdir(target):
            raise ValueError(
                f"model path {path!r}: refs/main points to commit {commit!r} "
                f"but snapshots/{commit}/ does not exist; the cache may be "
                "incomplete — re-download or pass the snapshot path explicitly")
        return target
    # 没有 refs/main：恰有一个快照才敢用，多个不猜
    entries = [e for e in os.listdir(snapshots)
               if os.path.isdir(os.path.join(snapshots, e))]
    if len(entries) == 1:
        return os.path.join(snapshots, entries[0])
    raise ValueError(
        f"model path {path!r} is an HF cache top-level directory without "
        f"refs/main and with {len(entries)} snapshots; pass the full snapshot "
        f"path ({os.path.join(path, 'snapshots', '<commit>')}) or an HF id")


def canonical_model_key(path: str) -> str:
    """进程内引擎缓存的归一化 key：解析表层目录 + realpath。

    同一份权重的表层目录 / 快照目录 / 符号链接写法归一到同一 key，
    task 与 reflection 混写也能共享引擎。HF id 不是本地路径，原样
    （小写化避免大小写差异；id 与本地路径混写仍视为不同，见模块注释）。
    """
    resolved = resolve_model_path(path)
    if os.path.isdir(os.path.expanduser(resolved)):
        return os.path.realpath(os.path.expanduser(resolved))
    return resolved.lower()
