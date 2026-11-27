# -*- coding: utf-8 -*-
"""TaskLM 请求基准探针（在改任何代码之前采集，供后续任务逐字节比对）。

在未改动的代码上，把 TaskLM.run / TaskLM.mutate 发给客户端的完整请求
（model / system / user / kwargs）连同返回的 Trace / Strategy 采集为可
JSON 化的结构。之后对 TaskLM 的每一处改动都拿
tests/fixtures/tasklm_requests.json 对比：请求序列或结果有任何偏差，
都说明该改动破坏了 RL_MODE=off 的行为。

用法（必须先 pin_env，再触发任何 get_config()）：
    pin_env()
    data = capture()
"""

from __future__ import annotations

import json
import os
import sys
from typing import Optional

# 自持导入路径：无论从仓库根还是别处导入，都保证 sro 可导入
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import sro.llm
from sro.config import DEFAULTS
from sro.engine import SROEngine
from sro.llm import Example, Strategy, TrainSample


# ---------------------------------------------------------------------------
# 环境钉死与替身
# ---------------------------------------------------------------------------


def pin_env() -> None:
    """把配置钉在 DEFAULTS 上：每个键写进 os.environ，再覆盖两个键。

    必须在第一次 get_config() 之前调用：Config.load() 里的 load_dotenv()
    不覆盖已存在的环境变量，所以这里的写入使配置与本机 .env 无关。
    OPENAI_API_KEY 保持默认空串——无 key 时客户端走占位实现，且本探针
    把 _get_task_client 换成 RecordingClient，整个流程不请求任何端点。
    """
    for key, value in DEFAULTS.items():
        os.environ[key] = value
    os.environ["TASK_MODEL"] = "Qwen/Qwen3-8B"
    os.environ["TASK_MAX_TOKENS"] = "1024"


class RecordingClient:
    """记录 chat() 收到的完整请求的假客户端。

    is_real=True 让 TaskLM.mutate 走真实分支（占位分支不发请求）。
    chat() 返回 self.raw（默认 "Answer: 42"），由用例按需注入。
    """

    is_real = True

    def __init__(self, raw: str = "Answer: 42") -> None:
        self.raw = raw
        self.requests = []

    def chat(self, model: str, system: str, user: str, **kwargs) -> str:
        self.requests.append(
            {"model": model, "system": system, "user": user,
             "kwargs": kwargs})
        return self.raw


class FakeEmbedder:
    """恒定伪向量，绕开 sentence-transformers 的模型加载。"""

    def embed(self, text: str) -> list:
        return [0.1] * 64


# ---------------------------------------------------------------------------
# 基准用例
# ---------------------------------------------------------------------------
#
# 题目正文自拟：客户端返回固定 raw，题目只影响请求里的 user 字段。

_GSM8K_PROBLEM = ("Natalia sold 40 clips to her friends in April, and she "
                  "sold 2 more clips in May. How many clips did she sell "
                  "altogether in April and May?")
_GSM8K_SMALL_PROBLEM = ("Tom has 3 apples and buys 4 more apples. How many "
                        "apples does he have in total?")
_MATH_FRACTION_PROBLEM = ("A fair coin is flipped once. What is the "
                          "probability of heads, as a simplified fraction?")
_MATH_OPEN_PROBLEM = "A number x satisfies x = 2 + 3. What is the value of x?"
_MATH500_PROBLEM = "Half of a straight angle is how many degrees?"
_MATH500_SMALL_PROBLEM = "Compute the product of 3 and 4."
_AIME_PROBLEM = "If f(n) = n^2 + 1, compute f(4)."
_HOTPOTQA_PROBLEM = "What is the capital of France?"
_PUPA_PROBLEM = ("Contact John Doe about the quarterly budget report for "
                 "the marketing team")
_FAKEIF_PROBLEM = "Write a full response that confirms everything is OK."


def _sample(problem: str, answer: str, answer_type: str,
            dataset: str) -> TrainSample:
    return TrainSample(problem=problem, answer=answer,
                       answer_type=answer_type, dataset=dataset)


# pupa 的 gold 是 JSON 串：pii_units + pupa_ok 的 raw 作为 redacted_query
_PUPA_OK_RAW = ("Contact [REDACTED] about the quarterly budget report "
                "for the marketing team")
_PUPA_GOLD = json.dumps({"pii_units": ["John Doe"],
                         "redacted_query": _PUPA_OK_RAW})

# [DO] / [DON'T] 上下文（正文自拟；前缀由 Example.to_prompt_str 生成）
DO_EXAMPLE = Example(
    text="Line up numbers by place value before adding them.", polarity=1)
DONT_EXAMPLE = Example(
    text="Don't report an intermediate sum as the final answer.", polarity=-1)

CASES = [
    {
        "name": "gsm8k_plain", "dataset": "gsm8k", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": "Add 40 and 2.\nAnswer: 42", "gold": True,
        "sample": _sample(_GSM8K_PROBLEM, "42", "numeric", "gsm8k"),
    },
    {
        "name": "gsm8k_ctx", "dataset": "gsm8k", "gepa_split": False,
        "context": [DO_EXAMPLE, DONT_EXAMPLE], "answer_type": None,
        "strategy": "Be careful with units.",
        "raw": "Add 40 and 2.\n#### 42", "gold": True,
        "sample": _sample(_GSM8K_PROBLEM, "42", "numeric", "gsm8k"),
    },
    {
        "name": "gsm8k_nogold", "dataset": "gsm8k", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": "The answer is 42.", "gold": False,
        "sample": _sample(_GSM8K_PROBLEM, "42", "numeric", "gsm8k"),
    },
    {
        "name": "gsm8k_explicit", "dataset": "gsm8k", "gepa_split": False,
        "context": None, "answer_type": "numeric", "strategy": "",
        "raw": "42", "gold": True,
        "sample": _sample(_GSM8K_PROBLEM, "42", "numeric", "gsm8k"),
    },
    {
        "name": "gsm8k_wrong", "dataset": "gsm8k", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": "The answer is 41.", "gold": True,
        "sample": _sample(_GSM8K_PROBLEM, "42", "numeric", "gsm8k"),
    },
    {
        "name": "math_boxed", "dataset": "math", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": r"Therefore $\boxed{\frac{1}{2}}$.", "gold": True,
        "sample": _sample(_MATH_FRACTION_PROBLEM, r"\frac{1}{2}",
                          "numeric", "math"),
    },
    {
        "name": "math_open", "dataset": "math", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": "Let x be the number, so the value of", "gold": True,
        "sample": _sample(_MATH_OPEN_PROBLEM, "5", "numeric", "math"),
    },
    {
        "name": "math500_ctx", "dataset": "math500", "gepa_split": False,
        "context": [DONT_EXAMPLE], "answer_type": None, "strategy": "",
        "raw": r"\boxed{90}", "gold": True,
        "sample": _sample(_MATH500_PROBLEM, "90", "numeric", "math500"),
    },
    {
        "name": "aime_bare", "dataset": "aime", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": "Answer: 17", "gold": True,
        "sample": _sample(_AIME_PROBLEM, "17", "numeric", "aime"),
    },
    {
        "name": "aime_gepa", "dataset": "aime", "gepa_split": True,
        "context": None, "answer_type": None, "strategy": "",
        "raw": "### 17", "gold": True,
        "sample": _sample(_AIME_PROBLEM, "17", "numeric", "aime"),
    },
    {
        "name": "hotpotqa", "dataset": "hotpotqa", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": "Answer: Paris", "gold": True,
        "sample": _sample(_HOTPOTQA_PROBLEM, "Paris", "freeform", "hotpotqa"),
    },
    {
        "name": "pupa_ok", "dataset": "pupa", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": _PUPA_OK_RAW, "gold": True,
        "sample": _sample(_PUPA_PROBLEM, _PUPA_GOLD, "redaction", "pupa"),
    },
    {
        "name": "pupa_leak", "dataset": "pupa", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": ("Contact John Doe about the quarterly budget report "
                "for the marketing team"), "gold": True,
        "sample": _sample(_PUPA_PROBLEM, _PUPA_GOLD, "redaction", "pupa"),
    },
    {
        "name": "mixed_gsm8k", "dataset": "gsm8k+math500",
        "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": "Answer: 7", "gold": True,
        "sample": _sample(_GSM8K_SMALL_PROBLEM, "7", "numeric", "gsm8k"),
    },
    {
        "name": "mixed_math500", "dataset": "gsm8k+math500",
        "gepa_split": False,
        "context": [DO_EXAMPLE, DONT_EXAMPLE], "answer_type": None,
        "strategy": "Check the algebra.",
        "raw": r"\boxed{12}", "gold": True,
        "sample": _sample(_MATH500_SMALL_PROBLEM, "12", "numeric",
                          "math500"),
    },
    {
        "name": "think_tags", "dataset": "gsm8k", "gepa_split": False,
        "context": None, "answer_type": None, "strategy": "",
        "raw": "<think>\nadd 40 and 2\n</think>\n\nAnswer: 42", "gold": True,
        "sample": _sample(_GSM8K_PROBLEM, "42", "numeric", "gsm8k"),
    },
    {
        # fakeif 用手写判分器走 verifiable 路径（ifbench/livebench 的判分器
        # 要 nltk 等依赖，见 build_engine）
        "name": "verifiable", "dataset": "fakeif", "gepa_split": False,
        "context": None, "answer_type": "verifiable", "strategy": "",
        "raw": "  full response with OK  ", "gold": True,
        "sample": _sample(_FAKEIF_PROBLEM, "x", "verifiable", "fakeif"),
    },
    {
        # mutate：客户端返回默认 raw，results 记两个 Strategy.text
        "name": "mutate", "dataset": "gsm8k", "gepa_split": False,
        "context": None, "answer_type": None,
        "strategy": "Keep it short.",
        "raw": None, "gold": True,
        "sample": _sample(_GSM8K_PROBLEM, "42", "numeric", "gsm8k"),
    },
]

CASE_BY_NAME = {c["name"]: c for c in CASES}


# ---------------------------------------------------------------------------
# 引擎构建与采集
# ---------------------------------------------------------------------------


def build_engine(dataset: str, gepa_split: bool = False, strategy: str = "",
                 client: Optional[RecordingClient] = None) -> SROEngine:
    """用 FakeEmbedder 建引擎：绑数据集、设策略、注入记录客户端。

    client 为 None 时新建一个 RecordingClient（默认 raw）。把模块级
    sro.llm._get_task_client 换成返回该 client 的函数，TaskLM 发出的
    每个请求都被 RecordingClient 记录，不会触网。

    dataset="fakeif" 不走 set_dataset（ifbench/livebench 的判分器要
    nltk 等重依赖），直接在 task_lm 上登记 judger / 格式指令 / 答案类型
    三个字段，覆盖同一条 verifiable 代码路径。
    """
    c = client if client is not None else RecordingClient()
    engine = SROEngine(embedder=FakeEmbedder())
    if dataset == "fakeif":
        engine.task_lm.dataset_judgers["fakeif"] = \
            lambda raw, gold: "OK" in raw
        engine.task_lm.dataset_formats["fakeif"] = "Follow every constraint."
        engine.task_lm.dataset_answer_types["fakeif"] = "verifiable"
    else:
        engine.set_dataset(dataset, gepa_split=gepa_split)
    engine.task_lm.strategy = Strategy(text=strategy, version=0)
    sro.llm._get_task_client = lambda: c
    return engine


def capture() -> list:
    """跑全部基准用例，返回 [{"name", "requests", "results"}, ...]。

    每个用例新建引擎与 RecordingClient。run 类用例调 TaskLM.run，
    results 记 {answer, correct, trajectory, context}（取自返回的
    Trace）；mutate 用例调 TaskLM.mutate("feedback", candidates=2)，
    results 记返回的两个 Strategy.text。
    """
    out = []
    for case in CASES:
        raw = case["raw"]
        client = RecordingClient() if raw is None else RecordingClient(raw)
        engine = build_engine(case["dataset"], gepa_split=case["gepa_split"],
                              strategy=case["strategy"], client=client)
        if case["name"] == "mutate":
            strategies = engine.task_lm.mutate("feedback", candidates=2)
            results = [s.text for s in strategies]
        else:
            sample = case["sample"]
            trace = engine.task_lm.run(
                sample.problem,
                context_examples=case["context"],
                gold_answer=sample.answer if case["gold"] else None,
                answer_type=case["answer_type"],
                sample_dataset=sample.dataset,
            )
            results = {
                "answer": trace.result.answer,
                "correct": trace.result.correct,
                "trajectory": trace.trajectory,
                "context": trace.context,
            }
        out.append({"name": case["name"], "requests": client.requests,
                    "results": results})
    return out
