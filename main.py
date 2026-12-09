"""SRO entry point.

- `python main.py --demo`          : built-in placeholder demo (no API key / dataset)
- `python main.py --dataset NAME`  : load a real dataset, run two-phase loop, save outputs

Datasets: gsm8k / math / math500 / aime / hotpotqa / ifbench / livebench / pupa
(need local data + API key; ifbench/livebench additionally need the verifier
deps in requirements-if.txt).

CLI args override .env values; .env overrides built-in defaults.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from datetime import datetime
from pathlib import Path

from sro import SROEngine, TrainSample, get_config
from sro.grading import GRADING_VERSION, hotpotqa_containment_match


def demo() -> None:
    """Built-in placeholder demo to validate data flow and branch logic."""
    engine = SROEngine(match_threshold=0.5, top_k=3)

    # Training set: problems + gold answers (reflection distinguishes correct/wrong)
    train_set = [
        TrainSample("Solve the equation 2x+3=7.", "2", "numeric"),
        TrainSample("A triangle has interior angles in ratio 1:2:3. Find the largest angle.", "90", "numeric"),
        TrainSample("Compute 1+2+...+100.", "5050", "numeric"),
        TrainSample("Simplify the fraction 12/18.", "2/3", "numeric"),
    ]
    # Test set (demo only: data-flow illustration, no gold answers required)
    test_set = [
        "Solve the equation 5x-2=13.",      # similar to a training problem
        "Prove that sqrt(2) is irrational.",  # dissimilar -> triggers dynamic learning
    ]

    print("########## Phase 1: Training & Reflection Loop ##########")
    engine.train_and_reflect(train_set, n_iters=2, verbose=True)

    print("\n########## Phase 2: Testing & Inference ##########")
    for q in test_set:
        print(f"\nQuestion: {q}")
        answer, meta = engine.inference(q, verbose=True)
        print(f"Branch: {meta['branch']} | dynamic_learning: {meta.get('dynamic_added')}")
        print(f"Answer: {answer}")


def _save_outputs(
    out_dir: Path, dataset: str, cfg, run_params: dict,
    history: list[dict], val_results: list[dict], engine: SROEngine,
    initial_baseline: list[dict] | None = None,
    no_pattern_rerun: list[dict] | None = None,
    empty_strategy: list[dict] | None = None,
    rl_block: dict | None = None,
    mode_results: dict[str, list[dict]] | None = None,
    only_pattern_results: dict[str, list[dict]] | None = None,
) -> None:
    """Save run artifacts to out_dir (mirrors gepa_aime_v3 multi-file output).

    run_params: the actual values used this run (CLI overrides applied),
    so config.json/summary.json reflect what executed, not the .env defaults.
    no_pattern_rerun: none 模式段的逐题结果（匹配链含 none 时；旧 Phase 2b）。
    mode_results: 匹配链逐模式逐题结果（off 模式）。多于一个模式时每个
    模式另写 val_results_<mode>.json，summary 加 match_modes 块；
    val_results.json 始终存第一个模式（兼容旧分析脚本）。
    only_pattern_results: Phase 2c 逐模式逐题结果（--only-pattern-rerun）：
    还原训练前 prompt、只用 pattern。每模式写 val_only_pattern_<mode>.json，
    summary 加 only_pattern_rerun 块与 pattern_only_gain（2c − Phase 0）。
    empty_strategy / rl_block: rl_only 模式的空策略对照逐题结果与 rl 汇总块。
    rl_block 非 None 时才写 summary 的 rl / empty_strategy 键与明细文件；
    为 None（RL_MODE=off）时输出与旧版完全一致。
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # config.json — full config snapshot via asdict (auto-captures all fields),
    # minus the API key (never write secrets to disk).
    config_snapshot = dataclasses.asdict(cfg)
    config_snapshot.pop("openai_api_key", None)
    config_snapshot["dataset"] = dataset
    config_snapshot.update(run_params)
    (out_dir / "config.json").write_text(
        json.dumps(config_snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    # summary.json — high-level training + final-eval results (uses actual run params)
    # 注意：val_results 现为最终评估集（test，GEPA 协议）的逐题结果；
    # val_correct/val_total/val_accuracy 字段名保留以兼容旧分析脚本，
    # 实际语义由 eval_on 字段标明（"test" 或回退 "val"）。
    val_correct = sum(1 for r in val_results if r["correct"])
    # val_results/baseline 不落盘明细（轨迹大）；基线只进 summary 汇总
    summary = {
        "dataset": dataset,
        "evo_mode": run_params["evo_mode"],
        "n_train": run_params["n_train"],
        "n_val": run_params["n_val"],
        "n_test": run_params["n_test"],
        "eval_on": run_params["eval_on"],
        "n_iters": run_params["n_iters"],
        "seed": run_params["seed"],
        "dynamic_learning": run_params["dynamic_learning"],
        "final_strategy_version": history[-1]["strategy_version"] if history else 0,
        "total_patterns": len(engine.kb.examples),
        "iterations": [
            {
                "iteration": h["iteration"],
                "evo_mode": h.get("evo_mode", "classic"),
                "accuracy": h.get("accuracy"),
                "new_patterns": h.get("new_patterns"),
                "patterns_total": h.get("patterns_total"),
                "strategy_version": h.get("strategy_version"),
                # GEPA-only fields (None in classic mode)
                "parent_idx": h.get("parent_idx"),
                "old_minibatch": h.get("old_minibatch"),
                "new_minibatch": h.get("new_minibatch"),
                "new_val_score": h.get("new_val_score"),
                "budget_used": h.get("budget_used"),
            }
            for h in history
        ],
        "val_correct": val_correct,
        "val_total": len(val_results),
        "val_accuracy": (val_correct / len(val_results) if val_results else 0.0),
        # 判分口径（26.12.1 审计 §8"可追溯"）：判决版本 + 各数据集主口径
        "grading": {
            "version": GRADING_VERSION,
            "hotpotqa_primary": "official_em",
        },
    }
    # 匹配链逐模式汇总（off 模式且链长 >1 时）：每个模式的 correct/accuracy
    if mode_results and len(mode_results) > 1:
        summary["match_modes"] = {
            m: {"correct": sum(1 for r in rows if r["correct"]),
                "total": len(rows),
                "accuracy": (sum(1 for r in rows if r["correct"]) / len(rows)
                             if rows else 0.0)}
            for m, rows in mode_results.items()
        }
    # Phase 2c 汇总（--only-pattern-rerun）：还原训练前 prompt、只用 pattern
    if only_pattern_results:
        def _op_block(rows):
            c = sum(1 for r in rows if r["correct"])
            return {"correct": c, "total": len(rows),
                    "accuracy": c / len(rows) if rows else 0.0}
        summary["only_pattern_rerun"] = {
            m: _op_block(rows) for m, rows in only_pattern_results.items()}
        # 规律积累净贡献 = 2c − Phase 0（同 prompt、有无 pattern 之差）；
        # Phase 0 被跳过时记 None
        if initial_baseline:
            base_acc = (sum(1 for r in initial_baseline if r["correct"])
                        / len(initial_baseline))
            summary["pattern_only_gain"] = {
                m: _op_block(rows)["accuracy"] - base_acc
                for m, rows in only_pattern_results.items()}
        else:
            summary["pattern_only_gain"] = None
    # HotpotQA 双口径汇总（审计 §6）：correct 字段 = 官方 EM；包含匹配
    # （旧口径，偏高 2–8pp）在各评测段另记，供跨口径对照，不参与训练
    hp_rows = [r for r in val_results if r.get("dataset") == "hotpotqa"]
    if hp_rows:
        def _hp_block(rows: list[dict] | None) -> dict | None:
            rows = [r for r in (rows or []) if r.get("dataset") == "hotpotqa"
                    or "dataset" not in r]
            if not rows:
                return None
            em = sum(1 for r in rows if r["correct"])
            cont = sum(1 for r in rows if r.get("containment_correct", r["correct"]))
            return {"total": len(rows), "em_correct": em,
                    "em_accuracy": em / len(rows),
                    "containment_correct": cont,
                    "containment_accuracy": cont / len(rows)}
        summary["hotpotqa_match_modes"] = {
            "final_eval": _hp_block(val_results),
            "initial_prompt": _hp_block(initial_baseline),
            "no_pattern_rerun": _hp_block(no_pattern_rerun),
            "empty_strategy": _hp_block(empty_strategy),
        }
    # 初始 prompt 基线（Phase 0）：训练前在同一评估集（test）上的成绩，
    # 与 Phase 2 最终成绩直接可比；提升量 = 最终 − 初始。
    if initial_baseline:
        base_correct = sum(1 for r in initial_baseline if r["correct"])
        summary["initial_prompt"] = {
            "correct": base_correct,
            "total": len(initial_baseline),
            "accuracy": (base_correct / len(initial_baseline)
                         if initial_baseline else 0.0),
        }
        if val_results:
            summary["val_improvement_vs_initial"] = (
                val_correct / len(val_results) - base_correct / len(initial_baseline))
    else:
        summary["initial_prompt"] = None
        summary["val_improvement_vs_initial"] = None
    # none 模式段（匹配链含 none 时）：同 strategy 关 pattern 与动态学习，
    # 与第一模式之差即 pattern 注入的净贡献（旧 Phase 2b 对照）
    if no_pattern_rerun:
        np_correct = sum(1 for r in no_pattern_rerun if r["correct"])
        summary["no_pattern_rerun"] = {
            "correct": np_correct,
            "total": len(no_pattern_rerun),
            "accuracy": (np_correct / len(no_pattern_rerun)
                         if no_pattern_rerun else 0.0),
        }
        if val_results:
            summary["pattern_injection_gain"] = (
                val_correct / len(val_results) - np_correct / len(no_pattern_rerun))
    else:
        summary["no_pattern_rerun"] = None
        summary["pattern_injection_gain"] = None
    # rl_only 模式（rl_block 非 None）：rl 汇总块 + 空策略对照汇总（格式同
    # no_pattern_rerun）；off 模式不进这里，summary 不新增任何键
    if rl_block is not None:
        summary["rl"] = rl_block
        if empty_strategy:
            es_correct = sum(1 for r in empty_strategy if r["correct"])
            summary["empty_strategy"] = {
                "correct": es_correct,
                "total": len(empty_strategy),
                "accuracy": (es_correct / len(empty_strategy)
                             if empty_strategy else 0.0),
            }
        else:
            summary["empty_strategy"] = None
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # strategy.txt — final long-term strategy full text
    (out_dir / "strategy.txt").write_text(
        engine.task_lm.strategy.text, encoding="utf-8")

    # patterns.json — all short-term patterns in the knowledge base
    patterns_out = [
        {"text": e.text, "polarity": e.polarity,
         "permanent": e.permanent, "source_run_id": e.source_run_id}
        for e in engine.kb.examples
    ]
    (out_dir / "patterns.json").write_text(
        json.dumps(patterns_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # val_results.json — per-question pred/gold/branch/correct + trajectory
    (out_dir / "val_results.json").write_text(
        json.dumps(val_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # 匹配链逐模式明细（链长 >1 时）：val_results_<mode>.json
    if mode_results and len(mode_results) > 1:
        for m, rows in mode_results.items():
            (out_dir / f"val_results_{m}.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # Phase 2c 明细：val_only_pattern_<mode>.json
    if only_pattern_results:
        for m, rows in only_pattern_results.items():
            (out_dir / f"val_only_pattern_{m}.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # val_no_pattern.json — Phase 2b 对照组逐题成绩（no-pattern rerun 开启时）
    if no_pattern_rerun is not None:
        (out_dir / "val_no_pattern.json").write_text(
            json.dumps(no_pattern_rerun, ensure_ascii=False, indent=2),
            encoding="utf-8")

    # empty_strategy.json — rl_only 空策略对照逐题成绩（rl_block 非 None 时）
    if empty_strategy is not None:
        (out_dir / "empty_strategy.json").write_text(
            json.dumps(empty_strategy, ensure_ascii=False, indent=2),
            encoding="utf-8")

    # history.json — per-iteration training records (incl. strategy snapshots)
    (out_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nOutputs saved to: {out_dir}")
    print("  - config.json        (run configuration snapshot)")
    print("  - summary.json       (training + val summary)")
    print("  - strategy.txt       (final long-term strategy)")
    print("  - patterns.json      (all short-term patterns)")
    print("  - val_results.json   (per-question results + trajectories)")
    print("  - history.json       (per-iteration training records)")
    if mode_results and len(mode_results) > 1:
        for m in mode_results:
            print(f"  - val_results_{m}.json (match-mode '{m}' per-question results)")
    if only_pattern_results:
        for m in only_pattern_results:
            print(f"  - val_only_pattern_{m}.json (only-pattern rerun, pre-training prompt)")
    if no_pattern_rerun is not None:
        print("  - val_no_pattern.json (no-pattern rerun per-question results)")
    if empty_strategy is not None:
        print("  - empty_strategy.json (rl_only empty-strategy control per-question results)")


def run_phase2(engine: SROEngine, eval_set, dataset: str,
               eval_name: str, mode: str | None = None) -> tuple[list[dict], int]:
    """Phase 2：在 eval_set 上逐题推理并判分，返回 (逐题结果, 正确数)。

    原 run_dataset 的内联循环原样搬出（打印与结果字段不变），仅判分一处
    改走 TaskLM.judge_output：内部同样按样本标签选判分器、verifiable/
    redaction 对完整 raw 判分，与原先 judger(raw/answer, gold) 的分派
    等价（set_dataset 总会注册判分器）。rl_only 模式复用本函数做
    Phase 2 标准流程评测。
    """
    mode_tag = f" [match={mode}]" if mode else ""
    print(f"\n########## Phase 2: Inference eval on {eval_name}{mode_tag} ({len(eval_set)} samples) ##########")
    val_results: list[dict] = []
    correct = 0
    for i, sample in enumerate(eval_set, 1):
        answer, meta = engine.inference(sample.problem, verbose=False,
                                        sample=sample)
        # grade with the per-sample judger (mixed datasets dispatch by tag;
        # verifiable/redaction judge the FULL raw response, consistent with
        # training — grading a short extracted answer would break constraints)
        _, ok = engine.task_lm.judge_output(meta.get("raw", ""), sample.answer,
                                            sample.answer_type, sample.dataset)
        correct += ok
        tag = "OK" if ok else "X"
        ds_tag = f" [{sample.dataset}]" if "+" in dataset else ""
        print(f"  [{i}/{len(eval_set)}]{ds_tag} {tag} | branch={meta['branch']}"
              f" | pred={answer[:40]!r} | gold={sample.answer[:40]!r}")
        row = {
            "index": i,
            "problem": sample.problem,
            "prediction": answer,
            "gold": sample.answer,
            "correct": bool(ok),
            "dataset": sample.dataset,
            "branch": meta["branch"],
            "dynamic_added": meta.get("dynamic_added", False),
            "matched_examples": meta.get("matched_examples", []),
            "raw": meta.get("raw", ""),
        }
        # HotpotQA 双口径（26.12.1 审计 §6）：主判决 = 官方 EM（上面的 ok），
        # 包含匹配另记一列，summary 里两个口径都汇总
        if sample.dataset == "hotpotqa":
            row["containment_correct"] = bool(
                hotpotqa_containment_match(answer, sample.answer))
        val_results.append(row)
    print(f"\n{eval_name} accuracy: {correct}/{len(eval_set)} = {correct / len(eval_set):.2%}")
    return val_results, correct


def _run_params(n_train, n_val, n_test, eval_name, n_iters, seed,
                dynamic_learning,
                evo_mode, train_retrieve_ctx, gepa_split, engine) -> dict:
    """构造 run_params（实际生效参数，写入 config.json / summary.json）。

    原 run_dataset 里的字典原样搬出：参数即字典读到的值；引擎侧字段
    （pattern_gen_mode、各温度/上限等）仍从 engine 读，与原先一致。
    """
    return {
        "n_train": n_train, "n_val": n_val, "n_test": n_test,
        "eval_on": eval_name, "n_iters": n_iters,
        "seed": seed, "dynamic_learning": dynamic_learning,
        "extract_patterns_on_reject": engine.extract_patterns_on_reject,
        "evo_mode": evo_mode, "train_retrieve_ctx": train_retrieve_ctx,
        "gepa_split": gepa_split,
        "max_metric_calls": engine.max_metric_calls,
        "minibatch_size": engine.minibatch_size,
        "max_prompt_length": engine.max_prompt_length,
        "pattern_gen_mode": engine.pattern_gen_mode,
        "test_match_method": "+".join(engine.test_match_methods),
        "only_pattern_rerun": get_config().only_pattern_rerun,
        "reflect_wrong_only": engine.reflect_wrong_only,
        "regularized_verify": engine.regularized_verify,
        "npo_window": engine.npo_window,
        "cross_aware_gen": engine.cross_aware_gen,
        "initial_prompt": engine.initial_prompt if engine.initial_prompt is not None else "",
        "initial_prompt_explicit": engine.initial_prompt is not None,
        # 实际生效值（CLI 覆盖后的），非 .env 快照
        "task_temperature": engine.task_lm.temperature,
        "reflection_temperature": engine.reflection_lm.temperature,
        "task_max_tokens": engine.task_lm.max_tokens,
        "reflection_max_tokens": engine.reflection_lm.max_tokens,
        "task_thinking_budget": engine.task_lm.thinking_budget,
        "reflection_thinking_budget": engine.reflection_lm.thinking_budget,
    }


def _default_output_dir(dataset: str) -> str:
    """默认输出目录：sro_output_<dataset（'+'→'_'）>_<时间戳>。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"sro_output_{dataset.replace('+', '_')}_{ts}"


def _run_rl_dataset(cfg, engine, train, eval_set, dataset, eval_name, output_dir,
                    skip_initial_baseline, seed, run_params,
                    val_set=None, n_iters=3) -> None:
    """rl_only / sro_then_rl 模式的整个流程 → 单端点四轮评测 → 落盘。

    sro_then_rl（M2）：先 SRO 进化（train_and_reflect，val_set 作接受判据），
    再用进化出的策略做 RL；SRO 迭代历史写 history.json（与 off 模式同键）。
    run_params 由 run_dataset 用与 off 路径同一份取值构造（请求的
    n_train/n_val/n_test 配额、实际收到的开关），这里原样使用、不再改写。
    """
    # sro.rl.pipeline 只在这里导入：RL_MODE=off 的进程不引入 trl/peft/vllm
    from sro.rl.pipeline import run_rl_only, rl_summary_block

    if output_dir is None:
        output_dir = _default_output_dir(dataset)
    rl = run_rl_only(engine, train, eval_set, dataset=dataset, eval_name=eval_name,
                     cfg=cfg, seed=seed, run_dir=os.path.join(output_dir, "rl"),
                     skip_initial_baseline=skip_initial_baseline,
                     run_phase2=run_phase2,
                     sro_first=(cfg.rl_mode == "sro_then_rl"),
                     n_iters=n_iters, val_set=val_set)
    _save_outputs(Path(output_dir), dataset, cfg, run_params,
                  rl.sro_history or [], rl.standard,
                  engine, initial_baseline=rl.initial_baseline,
                  no_pattern_rerun=rl.strategy_only,
                  empty_strategy=rl.empty_strategy,
                  rl_block=rl_summary_block(rl, cfg))


def run_dataset(
    dataset: str, n_train, n_val, n_test, n_iters: int,
    seed: int, dynamic_learning: bool, output_dir: str | None,
    evo_mode: str, train_retrieve_ctx: bool,
    gepa_split: bool = False, pattern_gen_mode: str | None = None,
    test_match_method: str | None = None, reflect_wrong_only: bool | None = None,
    regularized_verify: bool | None = None, npo_window: int | None = None,
    cross_aware_gen: bool | None = None,
    initial_prompt: str | None = None,
    extract_patterns_on_reject: bool | None = None,
    task_temperature: float | None = None,
    reflection_temperature: float | None = None,
    task_max_tokens: int | None = None,
    reflection_max_tokens: int | None = None,
    task_thinking_budget: int | None = None,
    reflection_thinking_budget: int | None = None,
    skip_initial_baseline: bool = False,
    max_metric_calls: int | None = None,
    only_pattern_rerun: str | None = None,
    minibatch_size: int | None = None,
    max_prompt_length: int | None = None,
) -> None:
    """Load a real dataset and run the two-phase loop, then save outputs.

    GEPA 协议三集分工：Phase 0 (optional) 初始 prompt 基线跑 test；
    Phase 1 在 train 上反思迭代，候选接受与否由 val 表现决定（gepa/npo 模式）；
    Phase 2 最终推理评估跑 test。test 为空时 Phase 0/2 回退用 val 并告警。
    test_match_method 可为加号链（llm+random+none）：训练一次，按序逐模式
    各评一遍 test；none = 不注入 pattern 且关动态学习（旧 Phase 2b 对照，
    链尾 +none 即旧 --test-no-pattern-rerun）。

    rl_only 模式（cfg.rl_mode != "off"）在 set_dataset 后转 _run_rl_dataset
    （RL 阶段 + 四轮评测），不走下面的两阶段循环。
    """
    from sro.datasets import load

    cfg = get_config()
    if cfg.rl_mode != "off":
        cfg.validate_rl()   # RL 配置不合法在这里就停，不等到数据集和模型加载完
    # 进程内引擎（is_vllm=true）不需要 API key，也不走占位实现；
    # 只有仍走 HTTP 的那一侧没 key 时才告警
    task_http = not cfg.task_is_vllm
    reflect_http = not cfg.reflect_is_vllm
    if (task_http or reflect_http) and not cfg.has_api_key:
        which = " and ".join(n for n, on in (("task", task_http), ("reflection", reflect_http)) if on)
        print(f"[WARN] OPENAI_API_KEY not set; the {which} HTTP client(s) will use "
              "placeholder replies (data-flow demo only). In-process vLLM engines "
              "(--task-is-vllm/--reflect-is-vllm) do not need a key.")

    print(f"########## Loading dataset: {dataset} ##########")
    # 单数据集配额必须是非负整数；混合数据集允许 int 或 "a,b" 字符串
    # （parse_mixed_count 在 load 内校验）
    if "+" not in dataset:
        try:
            n_train, n_val, n_test = int(n_train), int(n_val), int(n_test)
        except (TypeError, ValueError):
            raise ValueError(
                f"single dataset '{dataset}' requires integer n_train/n_val/n_test; "
                f"got {n_train!r}/{n_val!r}/{n_test!r} "
                f"(comma quotas like '50,30' are only valid for mixed 'a+b' datasets)")
        if min(n_train, n_val, n_test) < 0:
            raise ValueError("n_train/n_val/n_test must be non-negative")
    if cfg.math_min_level > 0 and "math" in dataset.split("+"):
        print(f"  [MATH] filtering pools to level >= {cfg.math_min_level} "
              f"before splitting (--math-min-level / MATH_MIN_LEVEL)")
    train, val, test = load(dataset, n_train=n_train, n_val=n_val,
                            n_test=n_test, seed=seed, gepa_split=gepa_split)
    print(f"  train: {len(train)} samples | val: {len(val)} samples"
          f" | test: {len(test)} samples")
    if not test:
        print("  [WARN] test set empty; Phase 0/2 fall back to val"
              " (NOT GEPA-protocol comparable).")
    eval_set = test if test else val
    eval_name = "test" if test else "val (fallback: empty test)"

    engine = SROEngine(
        match_threshold=cfg.match_threshold, top_k=cfg.top_k,
        dynamic_learning=dynamic_learning,
        evo_mode=evo_mode, train_retrieve_ctx=train_retrieve_ctx,
        max_metric_calls=(cfg.max_metric_calls if max_metric_calls is None
                          else max_metric_calls),
        minibatch_size=(cfg.minibatch_size if minibatch_size is None
                        else minibatch_size),
        max_prompt_length=(cfg.max_prompt_length if max_prompt_length is None
                           else max_prompt_length), seed=seed,
        pattern_gen_mode=pattern_gen_mode,
        test_match_method=test_match_method,
        reflect_wrong_only=reflect_wrong_only,
        regularized_verify=regularized_verify,
        npo_window=npo_window,
        cross_aware_gen=cross_aware_gen,
        initial_prompt=initial_prompt,
        extract_patterns_on_reject=extract_patterns_on_reject,
        task_temperature=task_temperature,
        reflection_temperature=reflection_temperature,
        task_max_tokens=task_max_tokens,
        reflection_max_tokens=reflection_max_tokens,
        task_thinking_budget=task_thinking_budget,
        reflection_thinking_budget=reflection_thinking_budget,
    )
    engine.set_dataset(dataset, gepa_split=gepa_split)   # inject the matching grader

    # rl_only：RL 阶段 + 单端点四轮评测，不走下面的 SRO 两阶段循环。
    # run_params 与 off 路径同一份取值（请求的配额、实际收到的开关）。
    if cfg.rl_mode != "off":
        run_params = _run_params(n_train, n_val, n_test, eval_name, n_iters, seed,
                                 dynamic_learning,
                                 evo_mode, train_retrieve_ctx, gepa_split, engine)
        _run_rl_dataset(cfg, engine, train, eval_set, dataset, eval_name,
                        output_dir, skip_initial_baseline, seed, run_params,
                        val_set=val, n_iters=n_iters)
        return

    # Phase 0：初始 prompt 基线（策略=初始版本、KB=空时硬答 val）。
    # 跳过时 summary 的 initial_prompt 字段记 null。
    initial_baseline: list[dict] | None = None
    if skip_initial_baseline:
        print("\n[Phase 0] initial-prompt baseline: skipped (--skip-initial-baseline)")
    else:
        initial_baseline = engine.run_initial_baseline(eval_set)

    # 训练前的策略快照：--only-pattern-rerun 对照用（"不改变 prompt"=
    # 还原到训练开始前的文本，含 gepa/npo 的兜底提示尚未注入的状态）
    pre_train_strategy = engine.task_lm.strategy

    print(f"\n########## Phase 1: Training & Reflection Loop ({n_iters} iters) ##########")
    history = engine.train_and_reflect(train, n_iters=n_iters, verbose=True,
                                       val_set=val)

    # Phase 2 按匹配模式链逐段评测：训练只做一次，每个模式把引擎切到
    # 对应模式后完整评一遍 eval_set。每段前重置 random 匹配的 RNG 到
    # seed，模式之间独立可比、不受链中位置影响。none 段同时关动态学习
    # （与旧 Phase 2b 对照同口径），跑完恢复。
    import random as _random
    mode_results: dict[str, list[dict]] = {}
    saved_dyn = engine.dynamic_learning
    for mode in engine.test_match_methods:
        engine.test_match_method = mode
        engine._random_match_rng = _random.Random(seed)
        engine.dynamic_learning = False if mode == "none" else saved_dyn
        try:
            rows, _ = run_phase2(engine, eval_set, dataset, eval_name, mode=mode)
        finally:
            engine.dynamic_learning = saved_dyn
        mode_results[mode] = rows
    first_mode = engine.test_match_methods[0]
    val_results = mode_results[first_mode]
    no_pattern_rerun = mode_results.get("none")

    # Phase 2c（--only-pattern-rerun）：还原训练前的 prompt，只用 pattern
    # 辅助评测。隔离"策略进化"与"规律积累"各自的贡献：
    #   Phase 2（进化策略+pattern）− Phase 2c（原策略+pattern）= 策略进化净贡献
    #   Phase 2c − Phase 0（原策略、无 pattern）= 规律积累净贡献
    # 匹配方法独立于 --test-match-method，同样支持加号链；none 拒绝
    # （还原 prompt 又不注入 pattern = Phase 0 重跑，无意义）。
    only_pattern_spec = (cfg.only_pattern_rerun if only_pattern_rerun is None
                         else only_pattern_rerun)
    # CLI 覆盖写回配置单例：run_params / config.json 记实际生效值
    cfg.only_pattern_rerun = only_pattern_spec
    only_pattern_results: dict[str, list[dict]] = {}
    if only_pattern_spec:
        from sro.engine import parse_match_methods
        op_modes = parse_match_methods(only_pattern_spec)
        if "none" in op_modes:
            raise ValueError(
                "--only-pattern-rerun: 'none' is not meaningful here "
                "(restored prompt + no patterns = Phase 0 rerun); "
                "use vector/llm/random")
        saved_strategy = engine.task_lm.strategy
        engine.task_lm.strategy = pre_train_strategy
        try:
            for mode in op_modes:
                engine.test_match_method = mode
                engine._random_match_rng = _random.Random(seed)
                engine.dynamic_learning = False if mode == "none" else saved_dyn
                print(f"\n########## Phase 2c: Only-pattern rerun "
                      f"[match={mode}, pre-training prompt] ##########")
                try:
                    rows, _ = run_phase2(engine, eval_set, dataset, eval_name,
                                         mode=f"only-pattern-{mode}")
                finally:
                    engine.dynamic_learning = saved_dyn
                only_pattern_results[mode] = rows
        finally:
            engine.task_lm.strategy = saved_strategy
            engine.test_match_method = first_mode

    # ---- save outputs ----
    run_params = _run_params(n_train, n_val, n_test, eval_name, n_iters, seed,
                             dynamic_learning,
                             evo_mode, train_retrieve_ctx, gepa_split, engine)
    if output_dir is None:
        output_dir = _default_output_dir(dataset)
    _save_outputs(Path(output_dir), dataset, cfg, run_params, history,
                  val_results, engine, initial_baseline, no_pattern_rerun,
                  mode_results=mode_results,
                  only_pattern_results=only_pattern_results or None)


def build_parser(cfg) -> argparse.ArgumentParser:
    """命令行解析器：既有参数 + RL 模式参数（帮助文本插值 .env 当前值）。"""
    parser = argparse.ArgumentParser(
        description="SRO: two-phase reflective self-evolution framework",
    )
    parser.add_argument("--demo", action="store_true", help="run built-in placeholder demo")
    parser.add_argument("--dataset", type=str, default=None,
                        help="dataset to run: gsm8k / math / math500 / aime / "
                             "hotpotqa / ifbench / livebench / pupa, or a mixed "
                             "pair 'a+b' (exactly 2, e.g. gsm8k+math500; "
                             "per-sample graders/formats dispatched by tag)")
    # these default to .env values; CLI overrides when provided.
    # n-train/n-val/n-test accept int OR "a,b" string for mixed datasets:
    # single number a = take a from EACH member dataset; "a,b" = a from
    # dataset 1, b from dataset 2. Validated in run_dataset / load.
    parser.add_argument("--n-train", type=str, default=str(cfg.n_train),
                        help=f"train samples: integer, or 'a,b' per-dataset quotas for "
                             f"mixed 'A+B' (single a = a from EACH dataset) "
                             f"(default from .env: {cfg.n_train})")
    parser.add_argument("--n-val", type=str, default=str(cfg.n_val),
                        help=f"val samples: integer or 'a,b' (same semantics as --n-train) "
                             f"(default from .env: {cfg.n_val})")
    parser.add_argument("--n-test", type=str, default=str(cfg.n_test),
                        help=f"test samples: integer or 'a,b' (same semantics as --n-train); "
                             f"ignored when --gepa-split (default from .env: {cfg.n_test})")
    parser.add_argument("--math-min-level", type=int, default=None,
                        help="MATH only (not math500): minimum difficulty level "
                             "1-5; pools are filtered BEFORE splitting (train/val/"
                             "test all filtered; also applies under --gepa-split). "
                             "0=no filtering (default from .env: MATH_MIN_LEVEL="
                             f"{cfg.math_min_level})")
    parser.add_argument("--n-iters", type=int, default=cfg.n_iters,
                        help=f"number of training iterations (default from .env: {cfg.n_iters})")
    parser.add_argument("--seed", type=int, default=cfg.seed,
                        help=f"random seed (default from .env: {cfg.seed})")
    parser.add_argument("--dynamic-learning", action="store_true",
                        default=cfg.dynamic_learning,
                        help="enable dynamic learning on miss (default from .env)")
    parser.add_argument("--no-dynamic", dest="dynamic_learning", action="store_false",
                        help="disable dynamic learning on miss")
    parser.add_argument("--evo-mode", choices=["gepa", "classic", "npo"],
                        default=cfg.evo_mode,
                        help=f"evolution mode: classic=full-train rounds / gepa=Pareto+budget / "
                             f"npo=single-lineage sliding-window teacher revision "
                             f"(default from .env: {cfg.evo_mode})")
    parser.add_argument("--max-metric-calls", type=int, default=None,
                        help="GEPA budget: max scored metric calls (minibatch + val evals) "
                             "before stopping the evolution loop; n_iters is ignored in "
                             "gepa mode (default from .env: MAX_METRIC_CALLS="
                             f"{cfg.max_metric_calls})")
    parser.add_argument("--minibatch-size", type=int, default=None,
                        help="GEPA minibatch size b: tasks per proposal pre-screen "
                             "(GEPA paper uses 3) (default from .env: MINIBATCH_SIZE="
                             f"{cfg.minibatch_size})")
    parser.add_argument("--max-prompt-length", type=int, default=None,
                        help="reject reflected strategies longer than this many chars "
                             "(GEPA paper has no cap; set large to approximate) "
                             f"(default from .env: MAX_PROMPT_LENGTH={cfg.max_prompt_length})")
    parser.add_argument("--npo-window", type=int, default=None,
                        help="NPO sliding-window size W: number of recent prompt versions the "
                             "teacher sees (default from .env: NPO_WINDOW; W=1 degrades to "
                             "memoryless single-round reflection)")
    parser.add_argument("--train-retrieve-ctx", action="store_true",
                        default=cfg.train_retrieve_ctx,
                        help="retrieve KB patterns during training (default from .env)")
    parser.add_argument("--no-train-ctx", dest="train_retrieve_ctx",
                        action="store_false",
                        help="disable KB retrieval during training")
    parser.add_argument("--gepa-split", action="store_true",
                        default=cfg.gepa_split,
                        help="all datasets: replicate GEPA-protocol splits, ignoring --n-train/--n-val/--seed "
                             "(fixed seed=0; aime=half/half+### prefix, hotpotqa/gsm8k/math/math500/ifbench=150/300, "
                             "livebench=3-way equal ~133/133, pupa=positional 111/111)")
    parser.add_argument("--pattern-gen-mode", choices=["basic", "rich"],
                        default=None,
                        help="short-term pattern generation mode: basic=max 6 patterns/reflect (default from .env), "
                             "rich=multi-angle extraction + error clustering (~6x more patterns, ~6x reflection cost)")
    parser.add_argument("--test-match-method", type=str, default=None,
                        help="test-time pattern matching: vector=cosine only (default from .env), "
                             "llm=vector recall + LLM applicability judge (retrieve-then-rerank, +1 LLM call per test question), "
                             "random=vector recall top-N + random k (no applicability judge; ablation), "
                             "none=no pattern injection and dynamic learning off (strategy-only). "
                             "Chain with '+' (e.g. llm+random+none) to train once and eval test "
                             "once per mode in order; +none replaces the old --test-no-pattern-rerun")
    parser.add_argument("--only-pattern-rerun", type=str, default=None,
                        help="after training, re-eval test with the PRE-training prompt "
                             "restored and patterns only (isolates strategy evolution from "
                             "pattern accumulation). Value = matching method(s), same syntax "
                             "as --test-match-method incl. '+' chains (e.g. vector+llm); "
                             "'none' rejected (that would just rerun Phase 0). "
                             "Writes val_only_pattern_<mode>.json + summary only_pattern_rerun "
                             "(default from .env: ONLY_PATTERN_RERUN, empty=off)")
    parser.add_argument("--reflect-wrong-only", action="store_true",
                        default=None,
                        help="STEVE-style error-driven reflection: extract lessons/diagnostics ONLY from "
                             "wrong traces, filtering out noisy gradients from already-correct examples "
                             "(default from .env: REFLECT_WRONG_ONLY)")
    parser.add_argument("--regularized-verify", action="store_true",
                        default=None,
                        help="STEVE regularized verification: gate candidate acceptance on the preservation "
                             "set (initial-correct val samples), rejecting updates whose minibatch gain "
                             "is outweighed by lambda_t * preservation regressions, lambda_t=1.5+0.1t "
                             "(default from .env: REGULARIZED_VERIFY; GEPA mode only)")
    parser.add_argument("--cross-aware-gen", action="store_true",
                        default=None,
                        help="cross-aware generation: pattern-extraction prompts see the current "
                             "long-term strategy, strategy-reflection prompts see existing KB "
                             "patterns; each side is told what the other already covers, so "
                             "patterns stay instance-level and strategy stays methodology-level "
                             "(avoid content overlap) (default from .env: CROSS_AWARE_GEN)")
    parser.add_argument("--no-cross-aware-gen", dest="cross_aware_gen",
                        action="store_false",
                        help="disable cross-aware generation (independent reflection prompts)")
    parser.add_argument("--initial-prompt", type=str, default=None,
                        help="override the default starting strategy text for task_lm "
                             "(e.g. GEPA's original INITIAL_WRITER_PROMPT). NOT passing it "
                             "(and empty .env INITIAL_PROMPT) = per-mode default (classic: "
                             "empty strategy, gepa/npo: generic fallback). Passing an "
                             "explicitly EMPTY or whitespace string (e.g. --initial-prompt "
                             "' ') = force an empty starting strategy: no gepa/npo fallback "
                             "prompt, task_lm gets only the dataset format instruction. "
                             "Works with --cross-aware-gen: pattern-extraction prompts see "
                             "this text as the current strategy from iteration 1 "
                             "(default from .env: INITIAL_PROMPT; env blank = not set)")
    parser.add_argument("--extract-patterns-on-reject", action="store_true",
                        default=None,
                        help="GEPA mode: still extract short-term patterns into KB from "
                             "REJECTED candidates (strict-improvement or STEVE-gate rejects); "
                             "maximizes experience reuse when training data is scarce, at the "
                             "risk of low-quality patterns (pair with high "
                             "PATTERN_DEDUP_THRESHOLD). Strategy is NOT updated on reject "
                             "(default from .env: EXTRACT_PATTERNS_ON_REJECT)")
    parser.add_argument("--no-extract-patterns-on-reject",
                        dest="extract_patterns_on_reject", action="store_false",
                        help="only extract patterns from accepted candidates (vanilla GEPA)")
    parser.add_argument("--task-temperature", type=float, default=None,
                        help=f"TaskLM sampling temperature (default from .env: "
                             f"{cfg.task_temperature}; 0.0=deterministic)")
    parser.add_argument("--reflection-temperature", type=float, default=None,
                        help=f"ReflectionLM sampling temperature (default from .env: "
                             f"{cfg.reflection_temperature})")
    parser.add_argument("--task-max-tokens", type=int, default=None,
                        help=f"TaskLM max output tokens per call (default from .env: "
                             f"{cfg.task_max_tokens})")
    parser.add_argument("--reflection-max-tokens", type=int, default=None,
                        help=f"ReflectionLM max output tokens per call (default from .env: "
                             f"{cfg.reflection_max_tokens})")
    parser.add_argument("--task-thinking-budget", type=int, default=None,
                        help=f"TaskLM thinking budget in tokens (vLLM endpoints only; "
                             f"0=unlimited, total capped by --task-max-tokens; >0 forces "
                             f"answer after budget via Qwen3 official early-close injection) "
                             f"(default from .env: {cfg.task_thinking_budget})")
    parser.add_argument("--reflection-thinking-budget", type=int, default=None,
                        help=f"ReflectionLM thinking budget (same semantics as "
                             f"--task-thinking-budget) (default from .env: "
                             f"{cfg.reflection_thinking_budget})")
    parser.add_argument("--task-is-vllm", action="store_true", default=None,
                        help="the task endpoint is a vLLM server: handle it with the "
                             "vLLM protocol (chat_template_kwargs thinking switch, thinking "
                             "budget two-pass, reasoning-field reassembly) instead of "
                             "base_url sniffing (default from .env: TASK_IS_VLLM)")
    parser.add_argument("--no-task-is-vllm", dest="task_is_vllm", action="store_false",
                        help="task endpoint is not vLLM (auto-detect by base_url)")
    parser.add_argument("--reflect-is-vllm", action="store_true", default=None,
                        help="the reflection endpoint is a vLLM server (same semantics "
                             "as --task-is-vllm) (default from .env: REFLECT_IS_VLLM)")
    parser.add_argument("--no-reflect-is-vllm", dest="reflect_is_vllm", action="store_false",
                        help="reflection endpoint is not vLLM (auto-detect by base_url)")
    parser.add_argument("--sro-vllm-quantization", type=str, default=None,
                        help="quantization for the in-process vLLM engines (only with "
                             "--task-is-vllm/--reflect-is-vllm). Values: '' (empty=bf16, no "
                             "quantization), bitsandbytes (on-the-fly 4-bit NF4, needs "
                             "pip install bitsandbytes, original weights OK), awq / gptq / "
                             "awq_marlin / gptq_marlin / fp8 (need pre-quantized weights; "
                             "fp8 needs Hopper+, not A800) "
                             "(default from .env: SRO_VLLM_QUANTIZATION)")
    parser.add_argument("--skip-initial-baseline", action="store_true",
                        help="skip the Phase 0 initial-prompt baseline on val "
                             "(saves |val| extra LLM calls; summary fields become null)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="output directory (default: sro_output_<dataset>_<timestamp>)")
    # ---- RL mode（--rl-mode rl_only；未给的参数沿用 .env 值）----
    parser.add_argument("--rl-mode", choices=["off", "rl_only", "sro_then_rl"],
                        default=cfg.rl_mode,
                        help=f"RL mode: off=default two-phase SRO loop / "
                             f"rl_only=LoRA GRPO training on a local Qwen3 model, "
                             f"then four evaluations (initial base weights, standard "
                             f"pipeline, strategy-only, empty-strategy control); "
                             f"sro_then_rl = SRO evolution first (Phase 1 as usual), "
                             f"then RL on the evolved strategy, then the same four "
                             f"evaluations; both need a local model path "
                             f"(--rl-model-path) and the RL dependencies "
                             f"(trl/peft/vllm) installed "
                             f"(default from .env: {cfg.rl_mode})")
    parser.add_argument("--rl-model-path", type=str, default=None,
                        help="local weight directory (or HF id) of the model to "
                             "RL-train; its name must contain 'qwen' (the thinking "
                             "switch is decided by the model name) "
                             "(default from .env: RL_MODEL_PATH)")
    parser.add_argument("--rl-steps", type=int, default=None,
                        help="RL optimizer steps (default from .env: RL_STEPS)")
    parser.add_argument("--rl-prompts-per-step", type=int, default=None,
                        help="prompts (problems) sampled per RL step "
                             "(default from .env: RL_PROMPTS_PER_STEP)")
    parser.add_argument("--rl-group-size", type=int, default=None,
                        help="GRPO group size: completions sampled per prompt "
                             "(default from .env: RL_GROUP_SIZE)")
    parser.add_argument("--rl-learning-rate", type=float, default=None,
                        help="RL learning rate (default from .env: RL_LEARNING_RATE)")
    parser.add_argument("--rl-lora-rank", type=int, default=None,
                        help="LoRA adapter rank used for RL training and serving "
                             "(default from .env: RL_LORA_RANK)")
    parser.add_argument("--rl-max-completion-tokens", type=int, default=None,
                        help="max tokens per RL rollout completion "
                             "(default from .env: RL_MAX_COMPLETION_TOKENS)")
    parser.add_argument("--rl-temperature", type=float, default=None,
                        help="RL sampling temperature (default from .env: RL_TEMPERATURE)")
    parser.add_argument("--rl-beta", type=float, default=None,
                        help="KL coefficient; 0 disables the reference model "
                             "(default from .env: RL_BETA)")
    parser.add_argument("--rl-loss-type", type=str, default=None,
                        help="GRPO loss type (e.g. dapo) "
                             "(default from .env: RL_LOSS_TYPE)")
    parser.add_argument("--rl-port", type=int, default=None,
                        help="port for the evaluation vllm serve endpoint "
                             "(default from .env: RL_PORT)")
    parser.add_argument("--rl-eval-gpu-mem-util", type=float, default=None,
                        help="Upper bound on the GPU memory fraction for the "
                             "evaluation vllm serve endpoint; it is lowered to "
                             "what is free on the GPU when the server starts "
                             "(default from .env: RL_EVAL_GPU_MEM_UTIL)")
    parser.add_argument("--rl-vllm", dest="rl_use_vllm",
                        action="store_true", default=None,
                        help="train with vLLM sampling; the positive counterpart "
                             "of --rl-no-vllm, overriding RL_USE_VLLM=false "
                             "from .env")
    parser.add_argument("--rl-no-vllm", dest="rl_use_vllm",
                        action="store_false", default=None,
                        help="train with transformers generation instead of vLLM "
                             "sampling (default from .env: RL_USE_VLLM)")
    return parser


def _apply_rl_overrides(cfg, args) -> None:
    """把 CLI 上显式给出的 RL / 端点参数拷到配置单例（run_dataset 读它）。

    None=该参数未给，沿用 .env 值；除这些字段外不动其它配置。
    task_is_vllm / reflect_is_vllm 也在这里生效：客户端工厂
    （_get_task_client / _get_reflection_client）首次调用时读单例。
    """
    for name in ("rl_mode", "rl_model_path", "rl_steps", "rl_prompts_per_step",
                 "rl_group_size", "rl_learning_rate", "rl_lora_rank",
                 "rl_max_completion_tokens", "rl_temperature", "rl_beta",
                 "rl_loss_type", "rl_use_vllm", "rl_port",
                 "rl_eval_gpu_mem_util",
                 "task_is_vllm", "reflect_is_vllm",
                 "sro_vllm_quantization"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)


def _apply_dataset_overrides(cfg, args) -> None:
    """CLI 显式给出的数据集侧参数写回配置单例（datasets.load 从单例读）。

    --math-min-level：None=未给，沿用 .env；给出时先校验 0-5。
    """
    if args.math_min_level is not None:
        from sro.config import _parse_math_min_level
        cfg.math_min_level = _parse_math_min_level(str(args.math_min_level))


def main() -> None:
    cfg = get_config()
    parser = build_parser(cfg)
    args = parser.parse_args()
    _apply_rl_overrides(cfg, args)
    _apply_dataset_overrides(cfg, args)

    if args.demo:
        demo()
    elif args.dataset:
        run_dataset(args.dataset, args.n_train, args.n_val, args.n_test,
                    args.n_iters,
                    args.seed, args.dynamic_learning, args.output_dir,
                    args.evo_mode, args.train_retrieve_ctx,
                    args.gepa_split, args.pattern_gen_mode,
                    args.test_match_method, args.reflect_wrong_only,
                    args.regularized_verify, args.npo_window,
                    args.cross_aware_gen, args.initial_prompt,
                    args.extract_patterns_on_reject,
                    args.task_temperature, args.reflection_temperature,
                    args.task_max_tokens, args.reflection_max_tokens,
                    args.task_thinking_budget, args.reflection_thinking_budget,
                    args.skip_initial_baseline,
                    args.max_metric_calls,
                    args.only_pattern_rerun,
                    args.minibatch_size,
                    args.max_prompt_length)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
