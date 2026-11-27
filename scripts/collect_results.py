# -*- coding: utf-8 -*-
"""跨 run 汇总：读若干 run 目录的 summary.json，合并成一张 Markdown 表。

独立小工具：不 import sro，只用标准库，off 与 rl_only 两种 run 并排对比。
用法（在仓库根目录）：python scripts/collect_results.py DIR [DIR ...]
行序保持参数顺序（off 在前、rl 在后即命令行上的书写顺序），方便直接
贴进对比报告；没有 summary.json 的目录跳过并向 stderr 提示一行。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from typing import Optional

# 表头（中文，供项目自己的报告使用；其余用户可见字符串为英文）
_HEADERS = ["运行目录", "dataset", "evo_mode", "rl_mode", "SRO 采样", "RL 采样",
            "初始", "标准评测", "单遍带策略", "单遍空策略"]

# accuracy 四列的固定顺序（rl.accuracy 与 off 回填共用同一行结构）
_ACC_KEYS = ("initial", "standard", "strategy_only", "empty_strategy")


def _base(run_dir: str) -> str:
    """目录名：去掉尾部斜杠后取 basename。"""
    return os.path.basename(os.path.normpath(run_dir))


def _dig(data, *keys):
    """逐层取键；任何一层不是 dict、缺键或值为 null 都返回 None。"""
    cur = data
    for key in keys:
        if not isinstance(cur, dict) or cur.get(key) is None:
            return None
        cur = cur[key]
    return cur


def _read_summary(run_dir: str) -> Optional[dict]:
    """读 run 目录下的 summary.json；文件缺失或内容不合法返回 None。"""
    path = os.path.join(run_dir, "summary.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _row(run_dir: str, summary: dict) -> dict:
    """把一份 summary.json 压成一行；缺的或为 null 的片段记 None，不在此报错。"""
    rl = summary.get("rl")
    if isinstance(rl, dict):
        # RL run：rl_mode / 采样数 / 四个准确率全部来自 rl 块，缺键回 None
        rl_mode = rl.get("mode")
        sro_samples = _dig(rl, "samples", "sro")
        rl_samples = _dig(rl, "budget", "rollouts")
        acc = rl.get("accuracy") if isinstance(rl.get("accuracy"), dict) else {}
        accuracy = {k: acc.get(k) for k in _ACC_KEYS}
    else:
        # off run：无 rl 块，准确率从顶层字段回填，empty_strategy 无来源
        rl_mode = "off"
        sro_samples = None
        rl_samples = None
        accuracy = {
            "initial": _dig(summary, "initial_prompt", "accuracy"),
            "standard": summary.get("val_accuracy"),
            "strategy_only": _dig(summary, "no_pattern_rerun", "accuracy"),
            "empty_strategy": None,
        }
    return {
        "dir": _base(run_dir),
        "dataset": summary.get("dataset"),
        "evo_mode": summary.get("evo_mode"),
        "rl_mode": rl_mode,
        "sro_samples": sro_samples,
        "rl_samples": rl_samples,
        "accuracy": accuracy,
    }


def collect_rows(dirs: list[str]) -> list[dict]:
    """每个含可读 summary.json 的目录压成一行，按参数顺序返回。

    行序不按目录名重排：保持调用方传入的顺序（命令行上 off 在前、
    rl 在后即书写顺序），与 tests/test_scripts.py 断言的行序一致。
    没有 summary.json 的目录跳过，并向 stderr 提示一行（英文），
    stdout 只留表格本身，便于重定向进报告。
    """
    rows = []
    for run_dir in dirs:
        summary = _read_summary(run_dir)
        if summary is None:
            print(f"skip {run_dir}: no readable summary.json", file=sys.stderr)
            continue
        rows.append(_row(run_dir, summary))
    return rows


def _text(value) -> str:
    """文本单元格：None 打全角破折号，其余按原样。"""
    return "—" if value is None else str(value)


def _int_cell(value) -> str:
    """整数单元格：None 打 —，整数按整数原样打印。"""
    return "—" if value is None else str(value)


def _frac(value) -> str:
    """分数单元格：None 打 —，数值保留两位小数。"""
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.2f}"
    return str(value)


def render_markdown(rows: list[dict]) -> str:
    """把 collect_rows 的结果渲染成 GitHub Markdown 表；空 rows 只有表头。"""
    lines = [
        "| " + " | ".join(_HEADERS) + " |",
        "| " + " | ".join(["---"] * len(_HEADERS)) + " |",
    ]
    for row in rows:
        acc = row.get("accuracy") or {}
        cells = [
            _text(row.get("dir")),
            _text(row.get("dataset")),
            _text(row.get("evo_mode")),
            _text(row.get("rl_mode")),
            _int_cell(row.get("sro_samples")),
            _int_cell(row.get("rl_samples")),
            _frac(acc.get("initial")),
            _frac(acc.get("standard")),
            _frac(acc.get("strategy_only")),
            _frac(acc.get("empty_strategy")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    """命令行入口：解析目录列表，打印合并后的 Markdown 表。"""
    parser = argparse.ArgumentParser(
        description="Collect summary.json from run directories into one Markdown table")
    parser.add_argument("dirs", nargs="+", metavar="DIR",
                        help="run directory containing summary.json (one or more)")
    args = parser.parse_args(argv)
    print(render_markdown(collect_rows(args.dirs)))


if __name__ == "__main__":
    # Windows 管道/重定向下 stdout 默认本地编码（GBK）；表头含中文与
    # 全角破折号，统一切到 utf-8（errors=replace 防个别目录名编码失败）
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
