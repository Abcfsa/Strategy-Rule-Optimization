# -*- coding: utf-8 -*-
"""IFBench 固定划分：取到的行是否固定、是否逐条等于 GEPA 工件用的行。

背景：旧 loader 从 IF_multi_constraints_upto5 parquet 读 prompt / instruction_id_list /
kwargs，而该 parquet 没有这三列；即使有，shuffle 后取的也不是 GEPA 的那 600 条。
现在只读仓库内的固定文件 sro/splits/ifbench_gepa.jsonl，按位置切：
  第 0–299 行 → val，第 300–599 行 → train，第 600–893 行 → test。
文件由 scripts/build_ifbench_split.py 从 GEPA 工件生成，布局与 GEPA 的
ifbench_data.py 一致（val_set=[:300]，train_set=[300:600]，test_set=全部 294 行）。

    python tests/test_ifbench_split.py

不触网、不用 GPU、不需要任何本地数据集。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from request_probe import pin_env  # noqa: E402

pin_env()

from sro import datasets  # noqa: E402
from sro.config import get_config  # noqa: E402

SPLIT = Path("sro/splits/ifbench_gepa.jsonl")
META = Path("sro/splits/ifbench_gepa.meta.json")

rows = [json.loads(l) for l in open(SPLIT, encoding="utf-8") if l.strip()]
meta = json.load(open(META, encoding="utf-8"))


def prompts(part):
    return [s.problem for s in part]


def gold_ok(s):
    g = json.loads(s.answer)
    assert g["prompt"] == s.problem
    assert g["instruction_id_list"], "empty instruction_id_list"
    assert len(g["instruction_id_list"]) == len(g["kwargs"])
    assert all(v is not None for kw in g["kwargs"] for v in kw.values()), "None left in kwargs"
    return g


# ---- 1. 文件完整性：行数、校验值、行内字段 ----
assert len(rows) == 894, len(rows)
assert len(meta) == 0 or meta["layout"]["n_train_file_rows"] == 600
# meta 里记的是写出时的 LF 字节；按 CRLF→LF 归一后再比，避免检出时的换行转换误报
assert hashlib.sha256(SPLIT.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == meta["sha256"], \
    "split file differs from meta"
for i, r in enumerate(rows):
    assert r.get("prompt") and r.get("instruction_id_list"), f"row {i} empty"
    assert len(r["instruction_id_list"]) == len(r["kwargs"]), f"row {i} malformed"
file_prompts = [r["prompt"] for r in rows]
assert len(set(file_prompts[:600])) == 600, "duplicate prompt in train-file rows"
assert len(set(file_prompts[600:])) == 294, "duplicate prompt in test rows"
assert not set(file_prompts[:600]) & set(file_prompts[600:]), "train/val rows overlap test rows"
print(f"1. file ok: {len(rows)} rows, sha256 matches meta, prompts unique per part")

# ---- 2. gepa_split：规模与位置 ----
train, val, test = datasets.load("ifbench", 0, 0, 0, 0, gepa_split=True)
assert (len(train), len(val), len(test)) == (150, 300, 294)
assert prompts(val) == file_prompts[0:300]
assert prompts(train) == file_prompts[300:450]
assert prompts(test) == file_prompts[600:894]
for s in train + val + test:
    assert s.answer_type == "verifiable"
    gold_ok(s)
print("2. gepa_split: train 150 = file rows 300-449 | val 300 = rows 0-299 | test 294 = rows 600-893")

# ---- 3. 固定：重复调用、换 seed、换模式，同一位置的行不变 ----
again = datasets.load("ifbench", 0, 0, 0, 12345, gepa_split=True)
assert [prompts(x) for x in again] == [prompts(x) for x in (train, val, test)]
t2, v2, e2 = datasets.load("ifbench", 150, 300, 294, seed=99)
assert [prompts(x) for x in (t2, v2, e2)] == [prompts(x) for x in (train, val, test)]
print("3. fixed: identical rows across calls, seeds, and gepa_split on/off")

# ---- 4. 普通模式：各集合按文件顺序取前 n 条 ----
t3, v3, e3 = datasets.load("ifbench", 50, 30, 150, seed=7)
assert (len(t3), len(v3), len(e3)) == (50, 30, 150)
assert prompts(t3) == file_prompts[300:350]
assert prompts(v3) == file_prompts[0:30]
assert prompts(e3) == file_prompts[600:750]
t4, v4, e4 = datasets.load("ifbench", 50, 30, 0, seed=7)
assert e4 == [] and prompts(t4) == prompts(t3) and prompts(v4) == prompts(v3)
# 超出可用行数时不会越界到别的集合
t5, v5, e5 = datasets.load("ifbench", 1000, 1000, 1000, seed=0)
assert (len(t5), len(v5), len(e5)) == (300, 300, 294)
assert prompts(t5) == file_prompts[300:600] and prompts(v5) == file_prompts[:300]
print("4. normal mode: first n rows of each part, in file order; n_test=0 gives empty test")

# ---- 5. 三个集合互不相交 ----
pt, pv, pe = set(prompts(t5)), set(prompts(v5)), set(prompts(e5))
assert not (pt & pv) and not (pt & pe) and not (pv & pe)
print("5. train / val / test are pairwise disjoint")

# ---- 6. IFBENCH_PATH 覆盖与报错 ----
cfg = get_config()
old = cfg.ifbench_path
try:
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "bad.jsonl"
        bad.write_text("\n".join(json.dumps(r) for r in rows[:10]) + "\n", encoding="utf-8")
        cfg.ifbench_path = str(bad)
        try:
            datasets.load("ifbench", 50, 30, 150, 0)
            raise AssertionError("short file should fail")
        except ValueError as e:
            assert "expected 894 rows" in str(e), e
        cfg.ifbench_path = str(Path(d) / "missing.jsonl")
        try:
            datasets.load("ifbench", 50, 30, 150, 0)
            raise AssertionError("missing file should fail")
        except FileNotFoundError:
            pass
finally:
    cfg.ifbench_path = old
try:
    datasets.load("ifbench", 0, 30, 150, 0)
    raise AssertionError("n_train=0 should fail")
except ValueError as e:
    assert "must both be > 0" in str(e), e
print("6. IFBENCH_PATH override: wrong row count / missing file / n_train=0 raise clear errors")

# ---- 7. 不依赖任何本地数据集目录 ----
src = Path(datasets.__file__).read_text(encoding="utf-8")
assert '"ifbench": repo_root.parent' not in src, "ifbench must not map to a local dataset dir"
assert "IF_multi_constraints_upto5" not in src, "loader must not read the IF-RLVR parquet"
print("7. loader has no dependency on IFBench_modelscope / parquet pools")

print("\nALL IFBENCH SPLIT CHECKS PASSED")
