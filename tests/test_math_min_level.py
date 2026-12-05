# -*- coding: utf-8 -*-
"""MATH_MIN_LEVEL / --math-min-level 回归测试。

覆盖：解析校验（0-5、非法值）、先筛后划（train/val/test 三集都筛、
筛选改变划分结果）、min_level=0 与旧行为逐项一致、gepa_split 下同样生效、
math500 不受影响、混合数据集只对 math 成员生效、level 缺失告警跳过、
筛空报错。合成 JSON 池，不读真实 MATH 数据、不联网、不用 GPU。

    python tests/test_math_min_level.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from request_probe import pin_env

pin_env()

import sro.config as config_mod
from sro.config import Config, _parse_math_min_level
from sro import datasets as D

FAILS: list[str] = []


def check(name, got, want):
    if got != want:
        FAILS.append(f"{name}: got {got!r}, want {want!r}")
        print(f"FAIL {name}: got {got!r}, want {want!r}")
    else:
        print(f"ok   {name}")


def raises(name, fn, exc=ValueError):
    try:
        fn()
    except exc:
        print(f"ok   {name}")
        return
    except Exception as e:
        FAILS.append(f"{name}: wrong exception {type(e).__name__}: {e}")
        print(f"FAIL {name}: wrong exception {type(e).__name__}")
        return
    FAILS.append(f"{name}: no exception")
    print(f"FAIL {name}: no exception")


# ---------------------------------------------------------------------------
# 1. 解析与配置
# ---------------------------------------------------------------------------
check("parse 0", _parse_math_min_level("0"), 0)
check("parse 5", _parse_math_min_level("5"), 5)
check("parse ws", _parse_math_min_level(" 3 "), 3)
raises("parse -1", lambda: _parse_math_min_level("-1"))
raises("parse 6", lambda: _parse_math_min_level("6"))
raises("parse abc", lambda: _parse_math_min_level("abc"))
raises("parse 2.5", lambda: _parse_math_min_level("2.5"))

check("default 0", Config.load().math_min_level, 0)
os.environ["MATH_MIN_LEVEL"] = "4"
check("env 4", Config.load().math_min_level, 4)
os.environ["MATH_MIN_LEVEL"] = "7"
raises("env invalid", Config.load)
os.environ["MATH_MIN_LEVEL"] = "0"

# ---------------------------------------------------------------------------
# 2. 合成 MATH 池：train 30 题（level 1-5 各 6）、test 15 题（各 3）
# ---------------------------------------------------------------------------
tmp = tempfile.mkdtemp(prefix="math_min_level_")
root = Path(tmp) / "MATH"


def write_pool(sub, per_level, bad_level=False):
    d = root / sub / "algebra"
    d.mkdir(parents=True)
    n = 0
    for lv in range(1, 6):
        for i in range(per_level):
            n += 1
            obj = {"problem": f"{sub} q{n} lv{lv}", "level": f"Level {lv}",
                   "type": "Algebra", "solution": f"so \\boxed{{{n}}}"}
            (d / f"{n}.json").write_text(json.dumps(obj), encoding="utf-8")
    if bad_level:
        n += 1
        obj = {"problem": f"{sub} q{n} nolevel", "type": "Algebra",
               "solution": f"so \\boxed{{{n}}}"}
        (d / f"{n}.json").write_text(json.dumps(obj), encoding="utf-8")
    return n


n_train_pool = write_pool("train", 6)
n_test_pool = write_pool("test", 3)

cfg = Config.load()
cfg.math_path = str(root)
config_mod._config = cfg   # 注入单例：_data_dir / _load_single 都读它


def levels_of(samples):
    # problem 里带 lv 标记，直接统计
    out = {}
    for s in samples:
        lv = int(s.problem.split("lv")[1])
        out[lv] = out.get(lv, 0) + 1
    return out


# min_level=0：与旧行为一致（全池、无筛选）
cfg.math_min_level = 0
tr0, va0, te0 = D.load("math", n_train=10, n_val=10, n_test=10, seed=42)
check("lv0 pool sizes", (len(tr0), len(va0), len(te0)), (10, 10, 10))
check("lv0 train all levels", sorted(levels_of(tr0 + va0 + te0)), [1, 2, 3, 4, 5])
# 直接调旧签名（不带 min_level）应与 load 完全一致
tr_old, va_old, te_old = D._load_math(10, 10, 10, 42)
check("lv0 equals legacy",
      ([s.problem for s in tr0], [s.problem for s in va0], [s.problem for s in te0]),
      ([s.problem for s in tr_old], [s.problem for s in va_old], [s.problem for s in te_old]))

# min_level=3：先筛后划，三集都只剩 level 3-5
cfg.math_min_level = 3
tr3, va3, te3 = D.load("math", n_train=10, n_val=8, n_test=10, seed=42)
# 官方 test 池 level>=3 仅 9 题，_take_first 自动 clamp（现有语义）
check("lv3 sizes", (len(tr3), len(va3), len(te3)), (10, 8, 9))
for name, part in (("train", tr3), ("val", va3), ("test", te3)):
    check(f"lv3 {name} min level", min(levels_of(part)), 3)
# 筛选改变划分：同 seed 下筛后 train 不是未筛 train 的子集关系能对上题号
check("lv3 train differs from lv0", [s.problem for s in tr3] != [s.problem for s in tr0], True)
# 池恰好用尽：level>=4 的 train 池 12 题，请求 8+4 正好
cfg.math_min_level = 4
tr4, va4, _ = D.load("math", n_train=8, n_val=4, n_test=0, seed=42)
check("lv4 exact pool", (len(tr4), len(va4)), (8, 4))
check("lv4 levels", min(levels_of(tr4 + va4)), 4)

# gepa_split：150/300 配额不变，池被筛小后按现有 clamp 规则收缩
# （train 优先吃满 → val=0 → _shuffle_split3 抛 Not enough data）
cfg.math_min_level = 5
raises("gepa lv5 pool too small",
       lambda: D.load("math", n_train=0, n_val=0, n_test=0, seed=0, gepa_split=True))
# gepa_split=True 且筛选后池足够：给 train 池补 level 5 题到 500，
# 150/300 配额可满足，验证 gepa 路径确实把 min_level 传进了 loader
d5 = root / "train" / "algebra"
for i in range(500):
    obj = {"problem": f"train extra{i} lv5", "level": "Level 5",
           "type": "Algebra", "solution": f"so \\boxed{{{1000 + i}}}"}
    (d5 / f"extra{i}.json").write_text(json.dumps(obj), encoding="utf-8")
cfg.math_min_level = 5
trg, vag, teg = D.load("math", n_train=0, n_val=0, n_test=0, seed=0, gepa_split=True)
check("gepa lv5 sizes", (len(trg), len(vag), len(teg)), (150, 300, 3))
check("gepa lv5 levels", min(levels_of(trg + vag + teg)), 5)

# 筛空报错
cfg.math_min_level = 5
root_empty = Path(tmp) / "EMPTY"
(root_empty / "train").mkdir(parents=True)
write_pool_dir = root_empty / "train" / "algebra"
write_pool_dir.mkdir()
obj = {"problem": "easy", "level": "Level 1", "solution": "\\boxed{1}"}
(write_pool_dir / "1.json").write_text(json.dumps(obj), encoding="utf-8")
cfg.math_path = str(root_empty)
raises("empty filtered pool", lambda: D.load("math", n_train=5, n_val=5, n_test=0, seed=42))
cfg.math_path = str(root)

# level 缺失：开筛选跳过并告警；不筛选照收
bad_root = Path(tmp) / "BADLV"


def write_pool_at(base, sub, per_level, bad_level=False):
    d = base / sub / "algebra"
    d.mkdir(parents=True)
    n = 0
    for lv in range(1, 6):
        for i in range(per_level):
            n += 1
            obj = {"problem": f"{sub} q{n} lv{lv}", "level": f"Level {lv}",
                   "type": "Algebra", "solution": f"so \\boxed{{{n}}}"}
            (d / f"{n}.json").write_text(json.dumps(obj), encoding="utf-8")
    if bad_level:
        n += 1
        obj = {"problem": f"{sub} q{n} nolevel", "type": "Algebra",
               "solution": f"so \\boxed{{{n}}}"}
        (d / f"{n}.json").write_text(json.dumps(obj), encoding="utf-8")


write_pool_at(bad_root, "train", 1, bad_level=True)
write_pool_at(bad_root, "test", 1)
cfg.math_path = str(bad_root)
cfg.math_min_level = 2
trb, vab, _ = D.load("math", n_train=3, n_val=2, n_test=0, seed=42)
check("bad level skipped", len(trb) + len(vab), 4)  # 5 题里 1 题无 level 被跳过
cfg.math_min_level = 0
trb0, vab0, _ = D.load("math", n_train=3, n_val=3, n_test=0, seed=42)
check("bad level kept when off", len(trb0) + len(vab0), 6)
cfg.math_path = str(root)

# ---------------------------------------------------------------------------
# 3. math500 不受影响；混合数据集只筛 math 成员
# ---------------------------------------------------------------------------
m500 = Path(tmp) / "MATH500"
m500.mkdir()
with open(m500 / "test.jsonl", "w", encoding="utf-8") as f:
    for i in range(20):
        f.write(json.dumps({"problem": f"m500 q{i}", "answer": str(i),
                            "level": "Level 1"}) + "\n")
cfg.math500_path = str(m500)
cfg.math_min_level = 5
tr5, va5, te5 = D.load("math500", n_train=5, n_val=5, n_test=5, seed=42)
check("math500 unaffected", (len(tr5), len(va5), len(te5)), (5, 5, 5))

trm, vam, tem = D.load("math+math500", n_train=5, n_val=5, n_test=5, seed=42)
math_tr = [s for s in trm if s.dataset == "math"]
m5_tr = [s for s in trm if s.dataset == "math500"]
check("mixed math filtered", min(levels_of(math_tr)), 5)
check("mixed math500 intact", len(m5_tr), 5)
# math 成员 test 池 level5 仅 3 题（clamp），math500 足量 5 题
check("mixed sizes", (len(trm), len(vam), len(tem)), (10, 10, 8))

# ---------------------------------------------------------------------------
# 4. CLI：--math-min-level 覆盖 .env；校验 0-5
# ---------------------------------------------------------------------------
import main as M

cfg.math_min_level = 0
parser = M.build_parser(cfg)
args = parser.parse_args(["--dataset", "math", "--math-min-level", "3"])
M._apply_dataset_overrides(cfg, args)
check("cli override", cfg.math_min_level, 3)
args = parser.parse_args(["--dataset", "math"])
M._apply_dataset_overrides(cfg, args)
check("cli absent keeps env", cfg.math_min_level, 3)
args = parser.parse_args(["--dataset", "math", "--math-min-level", "0"])
M._apply_dataset_overrides(cfg, args)
check("cli explicit 0", cfg.math_min_level, 0)
args = parser.parse_args(["--dataset", "math", "--math-min-level", "9"])
raises("cli invalid", lambda: M._apply_dataset_overrides(cfg, args))

print()
if FAILS:
    print(f"{len(FAILS)} FAILURES")
    sys.exit(1)
print("ALL PASS")
