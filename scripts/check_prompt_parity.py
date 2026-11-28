# -*- coding: utf-8 -*-
"""真机一致性自检：RL 训练侧与 SRO 评测侧看到的是不是同一份提示 / 判分。

背景：RL 训练时 TRL 在训练进程里用模型 chat template 渲染 prompt，
评测时由独立的 vllm serve 渲染同一份 messages。两边哪怕差一个 token，
RL 训练与 SRO 评测就不再作用在同一批提示上，而开发机上没有 GPU、
vLLM 和 transformers，什么都验不了。本脚本只在装好 requirements-rl.txt
的真机上运行，提供两个互斥模式：

  1. 提示一致性（--model-path）：取 train 前 n 题渲染 messages，本地
     apply_chat_template 与服务端 POST /tokenize 各算一遍 token id，
     逐题比对，打印 PARITY OK / PARITY FAILED。
  2. 判分一致性（--rollouts）：读 rollout 日志前 n 行，把 task_lm.client
     换成回放客户端（原样返回该行 completion），走 TaskLM.run 重新判分，
     与日志里的 correct 比对，打印 REWARD PARITY OK / FAILED。

模块级导入只有标准库；transformers / httpx / sro 都在函数体内导入，
importlib 加载本模块无副作用，本地测试只需要纯 Python 的 compare。
用法（在仓库根目录、真机上）：
  python scripts/check_prompt_parity.py --model-path /path/Qwen3-1.7B \
      --dataset gsm8k --gepa-split
  python scripts/check_prompt_parity.py --rollouts runs/x/rl/rollouts.jsonl \
      --dataset gsm8k
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

# vllm serve 子进程的日志落在当前目录，启动失败时可直接翻看
_VLLM_LOG = "check_prompt_parity-vllm.log"

# tokenizer 缓存：local_prompt_ids 按提示逐个调用，AutoTokenizer 只加载
# 一次（键为 model_path）。
_TOKENIZERS: dict = {}


def _get_tokenizer(model_path: str):
    """加载（并缓存）model_path 的 tokenizer。"""
    from transformers import AutoTokenizer

    tok = _TOKENIZERS.get(model_path)
    if tok is None:
        tok = AutoTokenizer.from_pretrained(model_path)
        _TOKENIZERS[model_path] = tok
    return tok


def local_prompt_ids(model_path: str, messages: list[dict]) -> list[int]:
    """训练侧（TRL）渲染出的 prompt token id 列表。

    与 TRL 1.19 渲染会话 prompt 的调用完全一致：
    apply_chat_template(conversation=[messages], tools=None,
    chat_template=None, add_generation_prompt=True, tokenize=True,
    return_dict=True, **chat_template_kwargs)，其中
    chat_template_kwargs = {"enable_thinking": False}（关思考）。
    取 input_ids[0]，元素转成普通 int。
    """
    tokenizer = _get_tokenizer(model_path)
    chat_template_kwargs = {"enable_thinking": False}
    result = tokenizer.apply_chat_template(
        conversation=[messages],
        tools=None,
        chat_template=None,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        **chat_template_kwargs,
    )
    return [int(t) for t in result["input_ids"][0]]


def server_prompt_ids(base_url: str, model: str, messages: list[dict]) -> list[int]:
    """评测侧（vllm serve）渲染出的 prompt token id 列表。

    POST {base_url}/tokenize，请求体带上与训练侧一致的
    add_generation_prompt 与 chat_template_kwargs（关思考）。
    响应的 tokens 即渲染结果——vLLM 0.34 的 TokenizeResponse.tokens
    是扁平的 list[int]（单条 messages 对应一条 id 序列，非嵌套）。
    """
    import httpx

    body = {
        "model": model,
        "messages": messages,
        "add_generation_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    # 端点在 127.0.0.1 上：不读环境变量里的 HTTP 代理（代理会把请求答成 5xx）
    with httpx.Client(trust_env=False, timeout=60.0) as client:
        resp = client.post(f"{base_url}/tokenize", json=body)
    resp.raise_for_status()
    return [int(t) for t in resp.json()["tokens"]]


def compare(local: list[list[int]], server: list[list[int]]) -> list[int]:
    """返回两边不一致的提示下标（纯 Python，本地可测）。

    逐下标比较整条 id 序列：序列里任一 token 不同、或两序列长度不等，
    都算该提示不一致；外层长度不等时，超出短侧的下标也计入。
    """
    bad = []
    for i in range(max(len(local), len(server))):
        a = local[i] if i < len(local) else None
        b = server[i] if i < len(server) else None
        if a != b:
            bad.append(i)
    return bad


class _ReplayClient:
    """判分回放客户端：chat 原样返回预存的 completion，不发任何请求。"""

    def __init__(self, completion: str) -> None:
        self.is_real = True
        self.completion = completion

    def chat(self, model: str, system: str, user: str, **kwargs) -> str:
        return self.completion


def _ensure_repo_on_path() -> None:
    """把仓库根目录加进 sys.path。

    直接 python scripts/check_prompt_parity.py 运行时，sys.path[0] 是
    scripts/ 目录，sro 包不在搜索路径上。
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)


def _read_rollout_rows(path: str, limit: int) -> list[dict]:
    """读 rollout 日志（JSON Lines）的前 limit 行；空行跳过。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def _first_token_diff(a: list[int],
                      b: list[int]) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """两条 id 序列里首个不同位置及两侧的 id；完全一致返回 (None, None, None)。

    某侧较短时，超出短侧的位置上该侧的 id 记 None。
    """
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else None
        y = b[i] if i < len(b) else None
        if x != y:
            return i, x, y
    return None, None, None


def run_prompt_mode(model_path: str, dataset: str, gepa_split: bool,
                    n: int, port: int) -> int:
    """模式 1：比对本地（TRL 渲染）与服务端（vllm serve 渲染）的 token。

    返回进程退出码：一致 0，不一致 1，无可检查 2。行数不足 n 时打一行
    英文提示后照常继续（结果行里的 n 用实际数量）。
    """
    _ensure_repo_on_path()
    from sro.config import get_config
    from sro.datasets import load
    from sro.engine import SROEngine
    from sro.rl.serving import BASE_MODEL_NAME, ServeSpec, VllmEndpoint

    # 数据集路径与划分参数取 .env / sro.config 默认（与 main.run_dataset
    # 调 load 的口径一致），--gepa-split 时数量参数被 GEPA 协议忽略
    cfg = get_config()
    engine = SROEngine()
    engine.set_dataset(dataset, gepa_split=gepa_split)
    train, _, _ = load(dataset, n_train=cfg.n_train, n_val=cfg.n_val,
                       n_test=cfg.n_test, seed=cfg.seed, gepa_split=gepa_split)
    samples = train[:n]
    # 空跑护栏：没有可检查的提示时绝不打印 OK（起 vLLM 之前就拦下）
    if not samples:
        print("PARITY ERROR: nothing to check")
        return 2
    if len(samples) < n:
        print(f"note: only {len(samples)} prompts available (asked for {n})")
    messages_list = [engine.task_lm.render_messages(s.problem, None, s.dataset)
                     for s in samples]
    print(f"rendered {len(messages_list)} prompts; tokenizing locally ...")
    local = [local_prompt_ids(model_path, m) for m in messages_list]

    spec = ServeSpec(model_path, port)   # adapter_dir=None：只起基座
    print(f"starting vllm serve on port {port} (log: {_VLLM_LOG}) ...")
    with VllmEndpoint(spec, _VLLM_LOG) as ep:
        server = [server_prompt_ids(ep.base_url, BASE_MODEL_NAME, m)
                  for m in messages_list]

    bad = compare(local, server)
    if not bad:
        print(f"PARITY OK ({len(local)} prompts)")
        return 0
    print(f"PARITY FAILED ({len(bad)}/{len(local)})")
    for i in bad[:3]:
        pos, x, y = _first_token_diff(local[i], server[i])
        print(f"  prompt {i}: first diff at token {pos}: local={x} "
              f"server={y} (len local={len(local[i])}, "
              f"server={len(server[i])})")
    return 1


def run_reward_mode(rollouts: str, dataset: str, n: int) -> int:
    """模式 2：rollout 日志里的 reward 与 TaskLM.run 的判分比对。

    返回进程退出码：一致 0，不一致 1，无可检查 2。行数不足 n 时打一行
    英文提示后照常继续（结果行里的 n 用实际数量）。
    """
    _ensure_repo_on_path()
    from sro.engine import SROEngine

    rows = _read_rollout_rows(rollouts, n)
    # 空跑护栏：文件为空 / 没有可检查的行时绝不打印 OK
    if not rows:
        print("REWARD PARITY ERROR: nothing to check")
        return 2
    if len(rows) < n:
        print(f"note: only {len(rows)} rows available (asked for {n})")
    engine = SROEngine()
    engine.set_dataset(dataset)
    bad = []
    for i, row in enumerate(rows):
        engine.task_lm.client = _ReplayClient(row["completion"])
        trace = engine.task_lm.run(
            row["user"], gold_answer=row["gold"],
            answer_type=row.get("answer_type"),
            sample_dataset=row.get("dataset") or "")
        if bool(trace.result.correct) != bool(row["correct"]):
            bad.append(i)
    if not bad:
        print(f"REWARD PARITY OK ({len(rows)}/{len(rows)})")
        return 0
    print(f"REWARD PARITY FAILED ({len(bad)}/{len(rows)})")
    shown = ", ".join(str(i) for i in bad[:5])
    more = f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""
    print(f"  mismatching rows: {shown}{more}")
    return 1


def main(argv: Optional[list[str]] = None) -> int:
    """命令行入口：解析参数、校验模式组合，分发到对应模式；返回退出码。"""
    parser = argparse.ArgumentParser(
        description="Check prompt / reward parity between RL training and "
                    "SRO evaluation (run on the GPU machine)")
    parser.add_argument("--model-path", type=str, default=None, metavar="P",
                        help="local weight directory or HF id; runs prompt-"
                             "parity mode (local vs vllm-serve tokenization)")
    parser.add_argument("--rollouts", type=str, default=None, metavar="FILE",
                        help="path to <run_dir>/rl/rollouts.jsonl; runs "
                             "reward-parity mode (replay completions through "
                             "TaskLM.run)")
    parser.add_argument("--dataset", type=str, default=None,
                        help="dataset name, e.g. gsm8k (binds the judger "
                             "and the format instructions)")
    parser.add_argument("--gepa-split", action="store_true",
                        help="use GEPA-protocol splits (prompt-parity mode "
                             "only)")
    parser.add_argument("--n", type=int, default=None,
                        help="number of prompts / rollout rows to check "
                             "(default: 150 in prompt mode, 200 in reward mode)")
    parser.add_argument("--port", type=int, default=None,
                        help="port for the vllm serve endpoint, prompt-parity "
                             "mode only (default: 8000)")
    args = parser.parse_args(argv)

    if args.model_path is None and args.rollouts is None:
        parser.error("choose a mode: --model-path P (prompt parity) or "
                     "--rollouts FILE (reward parity)")
    if args.model_path is not None and args.rollouts is not None:
        parser.error("--model-path and --rollouts are mutually exclusive")
    if not args.dataset:
        parser.error("--dataset is required (e.g. --dataset gsm8k)")
    if args.n is not None and args.n < 1:
        parser.error("--n must be >= 1")
    # 判分模式用不到的选项直接报错，不静默忽略
    if args.rollouts is not None:
        if args.gepa_split:
            parser.error("--gepa-split has no effect in reward mode "
                         "(--rollouts); remove it")
        if args.port is not None:
            parser.error("--port has no effect in reward mode (--rollouts); "
                         "remove it")

    if args.model_path is not None:
        return run_prompt_mode(args.model_path, args.dataset,
                               gepa_split=args.gepa_split,
                               n=args.n if args.n is not None else 150,
                               port=args.port if args.port is not None else 8000)
    return run_reward_mode(args.rollouts, args.dataset,
                           n=args.n if args.n is not None else 200)


if __name__ == "__main__":
    sys.exit(main())
