# -*- coding: utf-8 -*-
"""Build the fixed IFBench split file used by sro/datasets.py::_load_ifbench.

The file pins the exact rows that the GEPA paper's artifact uses, so the split no
longer depends on a parquet pool, its version, or a shuffle:

  gepa-ai/gepa-artifact  gepa_artifact/benchmarks/IFBench/ifbench_data.py
      val_set   = IFBench_train.jsonl[:300]
      train_set = IFBench_train.jsonl[300:600]
      test_set  = IFBench_test.jsonl (all rows, 294)

Output (written to the repo):
  sro/splits/ifbench_gepa.jsonl        rows 0..599 = train file rows 0..599,
                                     rows 600.. = test file rows in file order
  sro/splits/ifbench_gepa.meta.json    provenance: source repo, tree sha, sha256 digests

Usage:
  python scripts/build_ifbench_split.py <IFBench_train.jsonl> <IFBench_test.jsonl> \
      [--out-dir sro/splits] [--tree-sha <sha>]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

N_TRAIN_FILE_ROWS = 600   # val = [:300], train = [300:600]
SRC_REPO = "gepa-ai/gepa-artifact"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def check_rows(rows, name):
    seen = set()
    for i, r in enumerate(rows):
        prompt, ids, kwargs = r.get("prompt") or "", r.get("instruction_id_list") or [], r.get("kwargs") or []
        if not prompt or not ids:
            raise ValueError(f"{name} row {i}: empty prompt or instruction_id_list")
        if len(ids) != len(kwargs):
            raise ValueError(f"{name} row {i} (key={r.get('key')!r}): {len(ids)} ids vs {len(kwargs)} kwargs")
        if prompt in seen:
            raise ValueError(f"{name} row {i} (key={r.get('key')!r}): duplicate prompt")
        seen.add(prompt)
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_jsonl")
    ap.add_argument("test_jsonl")
    ap.add_argument("--out-dir", default="sro/splits")
    ap.add_argument("--tree-sha", default="", help="git tree sha of the source repo at fetch time")
    a = ap.parse_args()

    train_src, test_src = Path(a.train_jsonl), Path(a.test_jsonl)
    train_all = read_jsonl(train_src)
    test_all = read_jsonl(test_src)
    if len(train_all) < N_TRAIN_FILE_ROWS:
        raise SystemExit(f"need >= {N_TRAIN_FILE_ROWS} rows in {train_src}, got {len(train_all)}")
    train_rows = train_all[:N_TRAIN_FILE_ROWS]

    train_prompts = check_rows(train_rows, "train")
    test_prompts = check_rows(test_all, "test")
    overlap = train_prompts & test_prompts
    if overlap:
        raise SystemExit(f"{len(overlap)} prompts shared by train/val rows and test rows")

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "ifbench_gepa.jsonl"
    meta_path = out_dir / "ifbench_gepa.meta.json"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in train_rows + test_all:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    meta = {
        "source_repo": SRC_REPO,
        "source_tree_sha": a.tree_sha,
        "train_file": {
            "path": "gepa_artifact/benchmarks/IFBench/data/IFBench_train.jsonl",
            "rows_in_source": len(train_all), "rows_kept": len(train_rows), "sha256": sha256_file(train_src),
        },
        "test_file": {
            "path": "gepa_artifact/benchmarks/IFBench/data/IFBench_test.jsonl",
            "rows_in_source": len(test_all), "rows_kept": len(test_all), "sha256": sha256_file(test_src),
        },
        "layout": {
            "file": out.name,
            "n_train_file_rows": len(train_rows),
            "n_test_rows": len(test_all),
            "gepa_split": {"val": [0, 300], "train": [300, 600], "test": [len(train_rows), len(train_rows) + len(test_all)]},
        },
        "sha256": sha256_file(out),
    }
    # Path.write_text has no newline= before Python 3.10; open() works on 3.9 too
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {out}  rows={len(train_rows) + len(test_all)}  bytes={out.stat().st_size}")
    print(f"wrote {meta_path}")
    print(json.dumps(meta["layout"], ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
