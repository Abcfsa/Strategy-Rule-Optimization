"""数据集加载：HotpotQA / GSM8K / MATH / MATH-500 / AIME / IFBench / LiveBench / PUPA。

划分方法（train / val / test 三集，对齐 GEPA-original 协议）：
    - train：反思迭代的 rollout 池（minibatch 从中采样）
    - val：GEPA/NPO 模式下的接受判据与 Pareto 前沿评估集
    - test：优化结束后只评一次的最终报告集（Phase 0 基线也跑 test，直接可比）
    - 各数据集从其 train 池 shuffle 后切分：先取 n_val 做 val，再取 n_train 做 train，
      再取 n_test 做 test（val 在前，train 数量变动不影响 val 集稳定性；
      n_test=0 时 train/val 输出与旧版 _shuffle_split 完全一致）
    - HotpotQA 用原生 train/dev 文件：train 文件出 train，dev 文件出 val+test
    - GSM8K / MATH 的 test 用官方 test 文件（不参与 train/val 池）
    - AIME 用 aimo-validation-aime 作为 train+val 池；test 恒用
      MathArena___aime_2025（GEPA 协议：AIME 2025 的 30 题独立 test，
      gepa_split 与否皆然——2022-24 训练、2025 测试的时间外推划分）
    - gepa_split=True 时对所有数据集生效：忽略 n_train/n_val/n_test/seed，
      改用 GEPA_SPLIT_SIZES 固定规模 + seed=0（详见 load() docstring）
    - MATH-500 / LiveBench 是纯 test 集（无 train 标注），从池中切出
      train+val+test 供 SRO 两阶段闭环使用
    - IFBench 不走 shuffle：只读仓库内的固定文件 sro/splits/ifbench_gepa.jsonl，
      按位置切出 val / train / test（GEPA 工件用到的原行），不依赖数据池

判分逻辑在 sro/grading.py 内联实现（从 openai_api_test 移植的纯函数），
SRO 自包含。答案类型：
    gsm8k / aime / math / math500 → numeric（math 走 LaTeX 数值求值）
    hotpotqa            → freeform（SQuAD 风格归一化匹配）
    ifbench / livebench → verifiable（完整回答逐约束 check_following）
    pupa                → redaction（完整输出 PII 泄漏检查）

verifiable / redaction 两类的 answer 字段不是单个答案串，而是结构化约束的
JSON 编码（见 grading.py 各 judger 的 gold 约定）；engine 对这两类不做答案
抽取，直接把模型完整 raw 交给 judger。

数据集本地路径（相对 SRO 仓库根，可在 config 覆盖）：
    ../gsm8k/main/   ../MATH/   ../MATH-500/   ../HotpotQA/raw/   ../AIME/
    ../livebench_instruction_following/   ../PAPILLON/pupa/
IFBench 不需要本地数据集：固定文件在仓库内（IFBENCH_PATH 可换成另一份同格式文件）。
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import zlib
from pathlib import Path
from typing import Optional

from .config import get_config
from .grading import extract_boxed, get_judger
from .llm import TrainSample


# ---------------------------------------------------------------------------
# 切分工具
# ---------------------------------------------------------------------------


def _shuffle_split3(items: list, n_train: int, n_val: int, n_test: int,
                    seed: int):
    """shuffle 后依次切 val → train → test，返回 (train, val, test)。

    与旧版 _shuffle_split 的兼容性：n_test=0 时 train/val 的内容与顺序和
    旧版完全一致（同一 seed 下逐样本相同）。

    clamp 规则（池不足时按 train > val > test 优先级收缩）：
      - n_train = min(n_train, total)
      - n_val   = min(n_val,   total - n_train)
      - n_test  = min(n_test,  total - n_train - n_val)
      - 若请求了 test（n_test>0）但剩余池装不下：val/test 平分剩余（val 在前），
        保证 test 非空——test 为空会让三集协议失效，宁可 val 缩水。
    """
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    total = len(items)
    want_test = n_test > 0
    n_train = min(n_train, total)
    n_val = min(n_val, total - n_train)
    n_test = min(n_test, total - n_train - n_val)
    if want_test and n_test <= 0:
        rem = total - n_train
        if rem > 1:
            n_val = rem // 2
            n_test = rem - n_val
    if n_val <= 0 or n_train <= 0:
        raise ValueError(
            f"Not enough data: total={total}, n_train={n_train}, n_val={n_val}"
        )
    val = [items[i] for i in idx[:n_val]]
    train = [items[i] for i in idx[n_val:n_val + n_train]]
    test = [items[i] for i in idx[n_val + n_train:n_val + n_train + n_test]]
    return train, val, test


def _shuffle_split(items: list, n_train: int, n_val: int, seed: int):
    """旧接口兼容包装：返回 (train, val)。"""
    train, val, _ = _shuffle_split3(items, n_train, n_val, 0, seed)
    return train, val


def _take_first(items: list, n: int, seed: int) -> list:
    """shuffle(seed) 后取前 n 条（用于从官方 test 文件取固定规模 test 集）。"""
    if n <= 0:
        return []
    out = list(items)
    random.Random(seed).shuffle(out)
    return out[:min(n, len(out))]


def _data_dir(name: str) -> Path:
    """取数据集根目录（config 可覆盖，默认 ../<name>/）。"""
    cfg = get_config()
    p = getattr(cfg, f"{name}_path", None)
    if p:
        return Path(p)
    # 默认：SRO 仓库的同级目录
    repo_root = Path(__file__).resolve().parent.parent
    default = {
        "gsm8k": repo_root.parent / "gsm8k" / "main",
        "math": repo_root.parent / "MATH",
        "math500": repo_root.parent / "MATH-500",
        "hotpotqa": repo_root.parent / "HotpotQA" / "raw",
        "aime": repo_root.parent / "AIME",
        "livebench": repo_root.parent / "livebench_instruction_following",
        "pupa": repo_root.parent / "PAPILLON" / "pupa",
    }
    return default[name]


# ---------------------------------------------------------------------------
# QA / 数学类 loader（gsm8k / math / aime / hotpotqa）
# ---------------------------------------------------------------------------


def _gsm8k_items(parquet_path: Path) -> list[TrainSample]:
    """读一个 GSM8K parquet 为 TrainSample 列表。"""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("Loading GSM8K requires the datasets library: pip install datasets") from e
    ds = load_dataset("parquet", data_files={"train": str(parquet_path)})["train"]
    items: list[TrainSample] = []
    for it in ds:
        raw = it.get("answer", "")
        # GSM8K answer 格式：解题过程 #### 最终数字
        ans = raw.split("####")[-1].strip().replace(",", "") if "####" in raw else raw.strip()
        items.append(TrainSample(problem=it["question"], answer=ans, answer_type="numeric"))
    return items


def _load_gsm8k(n_train: int, n_val: int, n_test: int, seed: int):
    """GSM8K：train/val 从官方 train parquet 切；test 从官方 test parquet 取。"""
    d = _data_dir("gsm8k")
    train_items = _gsm8k_items(d / "train-00000-of-00001.parquet")
    train, val, _ = _shuffle_split3(train_items, n_train, n_val, 0, seed)
    test_path = d / "test-00000-of-00001.parquet"
    test: list[TrainSample] = []
    if n_test > 0:
        if not test_path.exists():
            raise FileNotFoundError(f"GSM8K test parquet not found: {test_path}")
        test = _take_first(_gsm8k_items(test_path), n_test, seed)
    return train, val, test


def _math_items(json_dir: Path, min_level: int = 0) -> list[TrainSample]:
    """读 MATH JSON 目录为 TrainSample 列表（答案取 solution 的 \\boxed{}）。

    min_level > 0 时先按官方难度级筛选（level 字段形如 "Level 3"），
    只保留 level >= min_level 的题；min_level=0 不筛选，行为与旧版一致。
    筛选在划分之前做（调用方拿到的已是筛后池）。level 缺失或不是
    "Level N"（1-5）写法时：开启筛选则跳过该题并计数告警，不筛选则照收。
    """
    items: list[TrainSample] = []
    skipped = 0
    for jsonf in json_dir.rglob("*.json"):
        with open(jsonf, encoding="utf-8") as f:
            obj = json.load(f)
        ans = extract_boxed(obj.get("solution", ""))
        if not ans:
            continue
        if min_level > 0:
            m = re.fullmatch(r"Level\s+([1-5])", str(obj.get("level", "")).strip())
            if m is None:
                skipped += 1
                continue
            if int(m.group(1)) < min_level:
                continue
        items.append(TrainSample(problem=obj["problem"], answer=ans, answer_type="numeric"))
    if skipped:
        print(f"[WARN] MATH {json_dir}: {skipped} items skipped "
              f"(missing/unparsable level field, MATH_MIN_LEVEL={min_level})")
    return items


def _load_math(n_train: int, n_val: int, n_test: int, seed: int,
               min_level: int = 0):
    """MATH：train/val 从官方 train 目录切；test 从官方 test 目录取。

    min_level（MATH_MIN_LEVEL / --math-min-level）> 0 时三集的源池都先按
    难度筛选再划分/抽取；=0 时与旧版逐项一致。
    """
    d = _data_dir("math")
    train_items = _math_items(d / "train", min_level)
    if min_level > 0 and not train_items:
        raise ValueError(
            f"MATH: no training items with level >= {min_level} under {d / 'train'}")
    train, val, _ = _shuffle_split3(train_items, n_train, n_val, 0, seed)
    test: list[TrainSample] = []
    if n_test > 0:
        test_dir = d / "test"
        if not test_dir.is_dir():
            raise FileNotFoundError(f"MATH test dir not found: {test_dir}")
        test = _take_first(_math_items(test_dir, min_level), n_test, seed)
    return train, val, test


def _load_math500(n_train: int, n_val: int, n_test: int, seed: int):
    """MATH-500：OpenAI 评测子集（test.jsonl，500 题），answer 字段直接给最终答案。

    纯 test 集（无 train 标注），从池中切出 train+val+test 供 SRO 两阶段
    闭环使用。判分复用 evaluate_math（LaTeX 归一化 + 数值求值），与 MATH
    全集同一 judger。
    """
    d = _data_dir("math500")
    items: list[TrainSample] = []
    with open(d / "test.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ans = (obj.get("answer") or "").strip()
            if not obj.get("problem") or not ans:
                continue
            items.append(TrainSample(problem=obj["problem"], answer=ans,
                                     answer_type="numeric"))
    return _shuffle_split3(items, n_train, n_val, n_test, seed)


def _aime_pool_items() -> list[TrainSample]:
    """读 aimo-validation-aime Arrow，构造样本列表（裸答案）。"""
    try:
        from datasets import Dataset
    except ImportError as e:
        raise ImportError("Loading AIME requires the datasets library: pip install datasets") from e
    d = _data_dir("aime")
    arrow = list((d / "AI-MO___aimo-validation-aime").rglob("*.arrow"))
    if not arrow:
        raise FileNotFoundError(f"AIME arrow not found under {d}")
    ds = Dataset.from_file(str(arrow[0]))
    items: list[TrainSample] = []
    for it in ds:
        problem = it.get("problem", it.get("question", ""))
        answer = str(it.get("answer", "")).strip()
        if problem and answer:
            items.append(TrainSample(problem=problem, answer=answer, answer_type="numeric"))
    return items


def _aime_2025_test_items() -> list[TrainSample]:
    """读 MathArena___aime_2025 Arrow（GEPA 协议的 AIME 独立 test 集，30 题）。"""
    try:
        from datasets import Dataset
    except ImportError as e:
        raise ImportError("Loading AIME-2025 requires the datasets library: pip install datasets") from e
    d = _data_dir("aime")
    arrow = list((d / "MathArena___aime_2025").rglob("*.arrow"))
    if not arrow:
        raise FileNotFoundError(
            f"AIME-2025 arrow not found under {d}/MathArena___aime_2025 "
            f"(required as GEPA-protocol test set for --gepa-split)")
    ds = Dataset.from_file(str(arrow[0]))
    items: list[TrainSample] = []
    for it in ds:
        problem = it.get("problem", it.get("question", ""))
        answer = str(it.get("answer", "")).strip()
        if problem and answer:
            items.append(TrainSample(problem=problem, answer=answer, answer_type="numeric"))
    return items


def _load_aime(n_train: int, n_val: int, n_test: int, seed: int,
               gepa_split: bool = False):
    """AIME：本地 Arrow，aimo-validation-aime 作为 train+val 池。

    gepa_split=True 时完全复刻 GEPA 的划分协议：
    - train/val：固定 random.Random(0) 打乱 aimo 池 + 对半切（45/45，忽略 seed）
    - test：MathArena___aime_2025 全部 30 题（GEPA 用 AIME 2025 做独立 test，
      论文中每题 5 次尝试取 pass@1——重复评估在 engine/main 层做，loader 只供题）
    - 三集答案统一加 "### " 前缀（GEPA 的答案格式）

    gepa_split=False 时：train/val 从 aimo 池 shuffle(seed) 切分；test 同样
    用 MathArena___aime_2025（2022-24 训练、2025 测试的时间外推划分在两种
    模式下都成立），取前 n_test 题（池仅 30 题，n_test>=30 时全取），答案
    保持裸格式（无 ### 前缀，与旧行为一致）。
    """
    items = _aime_pool_items()

    if gepa_split:
        # 复刻 GEPA init_dataset(): random.Random(0) 打乱 + 对半切 + ### 前缀
        random.Random(0).shuffle(items)
        mid = len(items) // 2
        train = items[:mid]
        val = items[mid:]
        test = _aime_2025_test_items()
        prefix = "### "
        for s in train + val + test:
            s.answer = prefix + s.answer
        return train, val, test

    train, val, _ = _shuffle_split3(items, n_train, n_val, 0, seed)
    test = _take_first(_aime_2025_test_items(), n_test, seed)
    return train, val, test


def _hotpotqa_problem(item: dict) -> str:
    """题目 + 原生 context 十段文档（distractor 阅读理解设置）。

    26.12.05 修复：旧版只取 question，丢掉 context（答案依据所在的
    参考文档），模型被迫闭卷作答——seed=42 的 300 题切片里 250 题的
    答案只出现在 context 中（tests/test_hotpotqa_loading.py）。
    现在把全部 10 段（2 段含依据 + 8 段干扰）按原始顺序拼进 problem，
    与官方 distractor 设置一致；段落顺序不打乱（打乱会改变干扰结构）。
    supporting_facts 不注入（那是答案位置标注，注入即泄题）。
    """
    parts = ["Context:"]
    for title, sentences in item.get("context", []):
        parts.append(f"{title}: " + " ".join(sentences))
    parts.append("")
    parts.append("Question: " + item["question"])
    return "\n".join(parts)


def _load_hotpotqa(n_train: int, n_val: int, n_test: int, seed: int):
    """HotpotQA：train 文件做 train 池，dev 文件做 val+test 池。

    与其他数据集不同：HotpotQA 用原生 train/dev 划分，不混合 shuffle。
    dev（7,405 题）shuffle(seed) 后前 n_val 做 val、随后 n_test 做 test
    （GEPA 协议 150/300/300 即 train 文件取 150、dev 切 300+300）。
    problem 含原生 context 十段文档（_hotpotqa_problem，distractor 设置）。
    """
    d = _data_dir("hotpotqa")
    train_path = d / "hotpot_train_v1.1.json"
    dev_path = d / "hotpot_dev_distractor_v1.json"

    def _read_all(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return [TrainSample(problem=_hotpotqa_problem(item), answer=item["answer"],
                            answer_type="freeform", query=item["question"])
                for item in data]

    train_items = _read_all(train_path)
    if n_train <= 0:
        raise ValueError(f"HotpotQA: n_train must be > 0, got n={n_train}")
    rng = random.Random(seed)
    rng.shuffle(train_items)
    train = train_items[:n_train]

    dev_items = _read_all(dev_path)
    rng_dev = random.Random(seed)
    rng_dev.shuffle(dev_items)
    if n_val <= 0:
        raise ValueError(f"HotpotQA: n_val must be > 0, got n={n_val}")
    val = dev_items[:n_val]
    test = dev_items[n_val:n_val + n_test] if n_test > 0 else []
    return train, val, test


# ---------------------------------------------------------------------------
# 指令跟随 / 隐私脱敏 loader
# ---------------------------------------------------------------------------


def _read_parquet_rows(path: Path) -> list:
    """读 parquet 为 list[dict]。优先 datasets 库，回退 pyarrow，都没有则报错。"""
    try:
        from datasets import load_dataset
        # 显式把文件映射到 "train" 键，绕过 datasets 按文件名推断 split 的行为
        # ——livebench 的 parquet 名为 test-*.parquet，若按名推断会被判为 test
        # split，split="train" 随即报错（对齐 _load_gsm8k 的成熟写法）。
        ds = load_dataset("parquet", data_files={"train": str(path)})["train"]
        return [dict(r) for r in ds]
    except ImportError:
        pass
    try:
        import pyarrow.parquet as pq
        return pq.read_table(str(path)).to_pylist()
    except ImportError as e:
        raise ImportError(
            f"Reading {path.name} needs 'datasets' or 'pyarrow': "
            f"pip install datasets  (or: pip install pyarrow)"
        ) from e


def _encode_if_gold(prompt: str, id_list, kwargs_list) -> str:
    """把 IF 约束编码为 gold JSON（grading._evaluate_if_style 解析）。

    kwargs 转 dict 列表并【剔除 None 值】：parquet 里每条 kwargs 带全量字段
    （大多为 null），不剔除会让 gold JSON 膨胀到 1-5KB 并原样注入反思 prompt，
    烧 token 且稀释诊断信号。judger 侧的 None 过滤保留作防御。
    """
    return json.dumps({
        "prompt": prompt,
        "instruction_id_list": list(id_list),
        "kwargs": [{k: v for k, v in dict(kw).items() if v is not None}
                   for kw in kwargs_list],
    }, ensure_ascii=False)


# IFBench 固定划分文件：GEPA 工件用到的 600 行训练文件 + 294 行测试集，
# 由 scripts/build_ifbench_split.py 生成（来源与 sha256 见 ifbench_gepa.meta.json）
IFBENCH_SPLIT_FILE = Path(__file__).resolve().parent / "splits" / "ifbench_gepa.jsonl"
IFBENCH_VAL = (0, 300)        # 文件行区间 [起, 止)：验证集
IFBENCH_TRAIN = (300, 600)    # 文件行区间 [起, 止)：训练集
IFBENCH_N_TEST_ROWS = 294     # 其后是测试集


def _load_ifbench(n_train: int, n_val: int, n_test: int, seed: int):
    """IFBench：固定划分，逐条对齐 GEPA 论文工件。

    只读仓库内的固定文件 sro/splits/ifbench_gepa.jsonl（IFBENCH_PATH 可指向另一份
    同格式文件）。不打乱，不依赖任何 parquet 数据池，换机器或数据副本版本都不变。
    文件由 scripts/build_ifbench_split.py 从 GEPA 工件生成，来源与校验值见同目录
    的 ifbench_gepa.meta.json：
      - 第 0–299 行   = 工件 IFBench_train.jsonl 的前 300 行 → 验证集
      - 第 300–599 行 = 工件 IFBench_train.jsonl 的第 300–599 行 → 训练集
      - 第 600–893 行 = 工件 IFBench_test.jsonl 的全部 294 行 → 测试集

    每个集合按文件顺序取前 n 条。gepa_split=True 时 n_train/n_val/n_test 为
    150/300/294，与工件 ifbench_data.py（val_set=[:300]，train_set=[300:600]，
    test_set=全部）逐条相同；seed 不参与划分。

    answer_type=verifiable，answer=约束 gold JSON；problem 用 prompt。
    """
    cfg = get_config()
    path = Path(cfg.ifbench_path) if cfg.ifbench_path else IFBENCH_SPLIT_FILE
    if not path.exists():
        raise FileNotFoundError(f"IFBench split file not found: {path}")

    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) != IFBENCH_TRAIN[1] + IFBENCH_N_TEST_ROWS:
        raise ValueError(
            f"{path}: expected {IFBENCH_TRAIN[1] + IFBENCH_N_TEST_ROWS} rows "
            f"(600 train-file rows + {IFBENCH_N_TEST_ROWS} test rows), got {len(rows)}"
        )

    def build(part: list, offset: int) -> list[TrainSample]:
        items: list[TrainSample] = []
        for i, it in enumerate(part):
            prompt = it.get("prompt") or ""
            ids = it.get("instruction_id_list") or []
            kwargs = it.get("kwargs") or []
            if not prompt or not ids:
                raise ValueError(
                    f"{path} row {offset + i} (key={it.get('key')!r}): "
                    f"empty prompt or instruction_id_list"
            )
            if len(ids) != len(kwargs):
                raise ValueError(
                    f"{path} row {offset + i} (key={it.get('key')!r}): {len(ids)} "
                    f"instruction ids vs {len(kwargs)} kwargs — data is malformed"
                )
            items.append(TrainSample(
                problem=prompt,
                answer=_encode_if_gold(prompt, ids, kwargs),
                answer_type="verifiable",
            ))
        return items

    v0, v1 = IFBENCH_VAL
    t0, t1 = IFBENCH_TRAIN
    val = build(rows[v0:v1][:n_val], v0) if n_val > 0 else []
    train = build(rows[t0:t1][:n_train], t0) if n_train > 0 else []
    test = build(rows[t1:], t1)[:max(n_test, 0)] if n_test > 0 else []
    if n_val <= 0 or n_train <= 0:
        raise ValueError(
            f"Not enough data: n_train={n_train}, n_val={n_val} must both be > 0"
        )
    return train, val, test


def _load_livebench(n_train: int, n_val: int, n_test: int, seed: int):
    """LiveBench 指令跟随：单轮（turns[0]）+ 经典 IFEval 约束。

    400 条全为单轮；problem 用 turns[0]，answer_type=verifiable。
    gepa_split 时对齐 GEPA LiveBench-Math 协议：seed=0 三等分（~133/133/134）。
    """
    d = _data_dir("livebench")
    pq_path = d / "data" / "test-00000-of-00001.parquet"
    if not pq_path.exists():
        raise FileNotFoundError(
            f"LiveBench parquet not found: {pq_path} "
            f"(if it is a git-lfs pointer, run `git lfs pull` in {d})"
        )
    rows = _read_parquet_rows(pq_path)
    items: list[TrainSample] = []
    for it in rows:
        turns = it.get("turns") or []
        prompt = turns[0] if turns else it.get("task_prompt", "")
        ids = it.get("instruction_id_list", [])
        kwargs = it.get("kwargs", [])
        if not prompt or not ids:
            continue
        if len(ids) != len(kwargs):
            raise ValueError(
                f"LiveBench row question_id={it.get('question_id')!r}: "
                f"{len(ids)} instruction ids vs {len(kwargs)} kwargs — data is malformed"
            )
        items.append(TrainSample(
            problem=prompt,
            answer=_encode_if_gold(prompt, ids, kwargs),
            answer_type="verifiable",
        ))
    return _shuffle_split3(items, n_train, n_val, n_test, seed)


def _load_pupa(n_train: int, n_val: int, n_test: int, seed: int,
               positional: bool = False):
    """PUPA 隐私脱敏：user_query 含 PII，要求输出脱敏后 query。

    answer_type=redaction，answer=gold JSON{pii_units, redacted_query}；
    problem 用含 PII 的 user_query。默认读 PUPA_New.csv（PUPA_PATH 可覆盖）。

    positional=True（GEPA 协议）：不 shuffle，按 csv 原始行序依次取
    n_train / n_val / n_test（GEPA 保留原始位置划分 111/111/221）。
    """
    d = _data_dir("pupa")
    cfg = get_config()
    # PUPA_PATH 可指到目录（取其下 PUPA_New.csv）或直接指到某个 csv
    # （如 PUPA_TNB.csv）；都未设时默认 <pupa 目录>/PUPA_New.csv
    if cfg.pupa_path:
        csv_path = Path(cfg.pupa_path)
        if csv_path.is_dir():
            csv_path = csv_path / "PUPA_New.csv"
    else:
        csv_path = d / "PUPA_New.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"PUPA csv not found: {csv_path} (set PUPA_PATH to a csv file or "
            f"the pupa directory)"
        )
    items: list[TrainSample] = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            query = (row.get("user_query") or "").strip()
            pii_raw = (row.get("pii_units") or "").strip()
            redacted = (row.get("redacted_query") or "").strip()
            if not query or not pii_raw:
                continue
            pii_units = [p.strip() for p in pii_raw.split("||") if p.strip()]
            items.append(TrainSample(
                problem=query,
                answer=json.dumps({"pii_units": pii_units,
                                   "redacted_query": redacted},
                                  ensure_ascii=False),
                answer_type="redaction",
            ))
    if positional:
        if n_train + n_val + n_test > len(items):
            raise ValueError(
                f"Not enough data: total={len(items)}, "
                f"need {n_train}+{n_val}+{n_test}")
        return (items[:n_train],
                items[n_train:n_train + n_val],
                items[n_train + n_val:n_train + n_val + n_test])
    return _shuffle_split3(items, n_train, n_val, n_test, seed)


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------

_LOADERS = {
    "gsm8k": _load_gsm8k,
    "math": _load_math,
    "math500": _load_math500,
    "aime": _load_aime,
    "hotpotqa": _load_hotpotqa,
    "ifbench": _load_ifbench,
    "livebench": _load_livebench,
    "pupa": _load_pupa,
}


# ---------------------------------------------------------------------------
# GEPA 协议划分（gepa_split=True 时对所有数据集生效）
# ---------------------------------------------------------------------------

# GEPA-original (arXiv:2507.19457) 的 (train, val, test) 规模：
#   HotpotQA 150/300/300 · AIME 45/45/30(2025 独立 test) · IFBench 150/300/294
#   LiveBench-Math ~123/~123/~122（seed=0 三等分） · PUPA 111/111/221（原始位置划分）
# GSM8K / MATH / MATH-500 为 GEPA 未使用的数据集，无论文规格，
# 对齐 GEPA 量级取 150/300/300（math500 池仅 500，test 取剩余 50；
# livebench 按本地 400 条三等分 133/133/134）。
# 本地池不足时按 _shuffle_split3 的 clamp 自动收缩。ifbench 例外：不 shuffle，
# 直接读仓库内固定文件的原行（val 300 / train 150 / test 294），逐条同 GEPA 工件。
GEPA_SPLIT_SIZES = {
    "gsm8k":     (150, 300, 300),
    "math":      (150, 300, 300),
    "math500":   (150, 300, 50),
    "hotpotqa":  (150, 300, 300),
    "ifbench":   (150, 300, 294),
    "livebench": (133, 133, 134),
    "pupa":      (111, 111, 221),
    # aime 走专属协议（对半切 + MathArena 2025 test），不走此表
}

GEPA_SPLIT_SEED = 0  # GEPA 固定划分 seed


def _load_single(dataset: str, n_train: int, n_val: int, n_test: int,
                 seed: int, gepa_split: bool):
    """单数据集加载（原 load 主体），返回未打标签的 (train, val, test)。

    math（不含 math500）额外带 MATH_MIN_LEVEL：从配置单例读（CLI 覆盖
    已由 main 写回单例），先筛池再划分；其余 loader 签名不变。
    """
    if dataset == "math":
        min_level = get_config().math_min_level
        if gepa_split:
            nt, nv, nte = GEPA_SPLIT_SIZES[dataset]
            return _LOADERS[dataset](nt, nv, nte, GEPA_SPLIT_SEED,
                                     min_level=min_level)
        return _LOADERS[dataset](n_train, n_val, n_test, seed,
                                 min_level=min_level)
    if gepa_split:
        if dataset == "aime":
            return _LOADERS[dataset](0, 0, 0, GEPA_SPLIT_SEED, gepa_split=True)
        nt, nv, nte = GEPA_SPLIT_SIZES[dataset]
        if dataset == "pupa":
            return _LOADERS[dataset](nt, nv, nte, GEPA_SPLIT_SEED, positional=True)
        return _LOADERS[dataset](nt, nv, nte, GEPA_SPLIT_SEED)
    return _LOADERS[dataset](n_train, n_val, n_test, seed)


def parse_mixed_count(spec, k: int, name: str) -> list[int]:
    """解析混合数据集的配额参数：单数字 a → [a]*k；"a,b"（恰好 k 个）→ 逐项。

    接受 int 或 str；其余形式（k±1 个数、负数、非数字、空串等）一律 ValueError。
    """
    if isinstance(spec, int):
        vals = [spec]
    elif isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",")]
        if not all(re.fullmatch(r"\d+", p) for p in parts):
            raise ValueError(
                f"invalid {name}={spec!r}: expect a single non-negative integer "
                f"or exactly {k} comma-separated integers")
        vals = [int(p) for p in parts]
    else:
        raise ValueError(f"invalid {name}={spec!r}: expect int or str")
    if len(vals) == 1:
        return vals * k
    if len(vals) == k:
        return vals
    raise ValueError(
        f"invalid {name}={spec!r}: got {len(vals)} numbers, "
        f"expect 1 or exactly {k} (one per dataset)")


def load_mixed(dataset: str, n_train=50, n_val=30, n_test=150,
               seed: int = 42, gepa_split: bool = False):
    """混合数据集（恰好 2 个，"a+b" 形式），返回带 dataset 标签的三集。

    各数据集独立划分（先分后混，保证各集内部 val/test 不与自己的 train 泄漏），
    样本打 dataset 标签，最后合并 shuffle（train/val/test 用同一 seed 派生的
    独立 rng）。

    gepa_split=True：两数据集各自按 GEPA 协议（GEPA_SPLIT_SIZES + seed=0）
    取 train/val/test，然后分别拼接；n_train/n_val/n_test/seed 全部忽略。

    gepa_split=False：配额参数各自独立解析（parse_mixed_count）：
      - 单数字 a：每个数据集各取 a（总量 2a）
      - "a,b"：数据集1 取 a、数据集2 取 b
    各数据集用独立 seed 派生（seed + crc32(name)%10000，跨进程稳定），
    避免同 seed 下各集打乱顺序耦合。
    """
    names = [n.strip() for n in dataset.split("+") if n.strip()]
    if len(names) != 2:
        raise ValueError(
            f"mixed dataset needs exactly 2 names joined by '+': {dataset!r}")
    unknown = [n for n in names if n not in _LOADERS]
    if unknown:
        raise ValueError(
            f"unknown dataset(s) {unknown}; choose from {list(_LOADERS)}")
    if names[0] == names[1]:
        raise ValueError(f"mixed dataset must combine two DIFFERENT datasets: {dataset!r}")

    if gepa_split:
        quotas = None  # GEPA 协议忽略配额
    else:
        tr = parse_mixed_count(n_train, 2, "n_train")
        vl = parse_mixed_count(n_val, 2, "n_val")
        te = parse_mixed_count(n_test, 2, "n_test")
        quotas = list(zip(tr, vl, te))

    trains, vals, tests = [], [], []
    for i, nm in enumerate(names):
        if gepa_split:
            t, v, e = _load_single(nm, 0, 0, 0, GEPA_SPLIT_SEED, gepa_split=True)
        else:
            nt, nv, nte = quotas[i]
            # crc32 跨进程稳定（内置 hash() 因 PYTHONHASHSEED 随机化，会破坏
            # 跨进程/对照实验的可复现性）
            sub_seed = seed + (zlib.crc32(nm.encode()) % 10000)
            t, v, e = _load_single(nm, nt, nv, nte, sub_seed, gepa_split=False)
        for s in t + v + e:
            s.dataset = nm
        trains.extend(t)
        vals.extend(v)
        tests.extend(e)
        print(f"  [mixed] {nm}: train {len(t)} | val {len(v)} | test {len(e)}")
    random.Random(seed).shuffle(trains)
    random.Random(seed + 1).shuffle(vals)
    random.Random(seed + 2).shuffle(tests)
    return trains, vals, tests


def load(dataset: str, n_train=50, n_val=30, n_test=150,
         seed: int = 42, gepa_split: bool = False):
    """加载指定数据集，返回 (train, val, test) 三元组（样本带 dataset 标签）。

    dataset: gsm8k / math / math500 / aime / hotpotqa / ifbench / livebench / pupa，
             或混合 "a+b"（恰好 2 个，见 load_mixed）。

    三集角色（对齐 GEPA-original 协议）：
      - train：反思迭代 rollout 池（minibatch 采样源）
      - val：GEPA/NPO 的接受判据与 Pareto 评估集
      - test：优化结束后只评一次的最终报告集

    n_train/n_val/n_test：单数据集时为 int；混合时可为 int（各集同额）或
    "a,b" 字符串（逐集配额）。

    gepa_split: True 时对**所有数据集**生效，复刻 GEPA 协议划分——忽略
    n_train / n_val / n_test / seed，改用 GEPA_SPLIT_SIZES 与 GEPA_SPLIT_SEED：
      - aime:      Random(0) 打乱 aimo 池对半切 45/45 + "### " 前缀；
                   test = MathArena___aime_2025 全部 30 题（GEPA 独立 test 协议）。
                   非 gepa_split 时 aime 的 test 同样取 aime_2025（前 n_test 题，
                   裸答案格式）——两种模式 test 同源
      - pupa:      原始位置划分，不 shuffle，111/111/221
      - livebench: Random(0) 打乱后三等分 ~133/133/134（GEPA LiveBench 协议）
      - hotpotqa:  train 文件取 150；dev 文件 shuffle(0) 后 300 val + 300 test
      - gsm8k / math: train 池 shuffle(0) 切 150/300；官方 test 文件取 300
      - math500:  纯 test 池 shuffle(0) 切三段（池不足自动 clamp）
      - ifbench:  不 shuffle；固定文件按位置切 val 300 / train 150 / test 294
    混合 + gepa_split：两集各按上述协议取数后 train/val/test 分别拼接。
    """
    if "+" in dataset:
        return load_mixed(dataset, n_train, n_val, n_test, seed, gepa_split)
    if dataset not in _LOADERS:
        raise ValueError(f"unknown dataset '{dataset}'; choose from {list(_LOADERS)}")
    train, val, test = _load_single(dataset, n_train, n_val, n_test,
                                    seed, gepa_split)
    for s in train + val + test:
        s.dataset = dataset
    return train, val, test


# 兼容 engine.set_dataset 的旧接口
def _import_eval(dataset: str):
    """返回 (judger, None)，judger 来自 sro/grading。"""
    return get_judger(dataset), None
