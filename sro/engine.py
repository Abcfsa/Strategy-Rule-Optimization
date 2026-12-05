"""SROEngine —— 编排两阶段闭环。

阶段一 train_and_reflect：TaskLM→反思→产出短期规律+长期策略→
                       用长期策略迭代 TaskLM prompt（候选→打分→筛选）→ 闭环。
阶段二 inference：测试题→向量检索短期规律→命中/不匹配两分支→回答。
"""

from __future__ import annotations

import random
from typing import Optional

from .llm import (
    Embedder,
    Example,
    ReflectionLM,
    Strategy,
    TaskLM,
    Trace,
    TrainSample,
)
from .knowledge import KnowledgeBase


MATCH_METHODS = ("vector", "llm", "random", "none")


def parse_match_methods(spec: str) -> list[str]:
    """解析匹配模式链："llm" → ["llm"]；"llm+random+none" → 三段。

    成员必须是 vector/llm/random/none；空段、未知成员、重复成员都报错
    （重复没有意义：同一模式评两遍结果相同，徒增预算）。
    """
    parts = [p.strip().lower() for p in str(spec).split("+")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"test_match_method: empty segment in {spec!r}")
    for p in parts:
        if p not in MATCH_METHODS:
            raise ValueError(
                f"test_match_method: unknown mode {p!r} in {spec!r}; "
                f"choose from {'/'.join(MATCH_METHODS)}, joined with '+' "
                f"for sequential eval passes (e.g. llm+random+none)")
    if len(set(parts)) != len(parts):
        raise ValueError(f"test_match_method: duplicate mode in {spec!r}")
    return parts


def _clean_markdown(text: str) -> str:
    """Strip ``` code fence wrapping from reflection output."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _default_prompt() -> str:
    """GEPA mode initial prompt when no strategy is set (generic, not AIME-specific)."""
    return (
        "You are an expert problem solver. Read the problem carefully, reason "
        "step by step, and produce the final answer in the format specified by "
        "the task. Double-check your answer before outputting it."
    )


class SROEngine:
    """系统编排器，持有两个 LM 与一个共享知识库。"""

    def __init__(
        self,
        task_lm: Optional[TaskLM] = None,
        reflection_lm: Optional[ReflectionLM] = None,
        embedder: Optional[Embedder] = None,
        kb: Optional[KnowledgeBase] = None,
        match_threshold: float = 0.6,   # 命中阈值
        top_k: int = 3,                  # 检索条数
        dynamic_learning: bool = True,   # miss 时是否走动态学习
        evo_mode: str = "classic",
        train_retrieve_ctx: bool = True,
        max_metric_calls: int = 150,
        minibatch_size: int = 8,
        max_prompt_length: int = 2000,
        seed: int = 42,
        pattern_gen_mode: Optional[str] = None,   # None=读 .env；basic/rich
        pattern_dedup_threshold: Optional[float] = None,  # None=读 .env
        test_match_method: Optional[str] = None,  # None=读 .env；vector/llm/random
        reflect_wrong_only: Optional[bool] = None,  # None=读 .env；STEVE式错误驱动
        cross_aware_gen: Optional[bool] = None,  # None=读 .env；跨感知生成
        initial_prompt: Optional[str] = None,  # None=读 .env；替代默认起始 strategy 文本
        regularized_verify: Optional[bool] = None,  # None=读 .env；STEVE正则化验证门控
        npo_window: Optional[int] = None,           # None=读 .env；NPO滑动窗口W
        extract_patterns_on_reject: Optional[bool] = None,  # None=读 .env；GEPA拒绝时仍提取patterns
        task_temperature: Optional[float] = None,   # None=读 .env；CLI 覆盖 TaskLM 温度
        reflection_temperature: Optional[float] = None,  # None=读 .env
        task_max_tokens: Optional[int] = None,      # None=读 .env；CLI 覆盖 TaskLM 输出上限
        reflection_max_tokens: Optional[int] = None,  # None=读 .env
        task_thinking_budget: Optional[int] = None,   # None=读 .env；vLLM 思考预算
        reflection_thinking_budget: Optional[int] = None,  # None=读 .env
    ) -> None:
        from .config import get_config
        cfg = get_config()
        self.embedder = embedder or Embedder()
        self.task_lm = task_lm or TaskLM(
            self.embedder, temperature=task_temperature,
            max_tokens=task_max_tokens,
            thinking_budget=task_thinking_budget)
        self.reflection_lm = reflection_lm or ReflectionLM(
            self.embedder, pattern_gen_mode=pattern_gen_mode,
            reflect_wrong_only=reflect_wrong_only,
            cross_aware_gen=cross_aware_gen,
            temperature=reflection_temperature,
            max_tokens=reflection_max_tokens,
            thinking_budget=reflection_thinking_budget)
        dedup = (cfg.pattern_dedup_threshold
                 if pattern_dedup_threshold is None else pattern_dedup_threshold)
        self.kb = kb or KnowledgeBase(self.embedder, dedup_threshold=dedup)
        self.pattern_gen_mode = self.reflection_lm.pattern_gen_mode
        self.reflect_wrong_only = self.reflection_lm.reflect_wrong_only
        self.cross_aware_gen = self.reflection_lm.cross_aware_gen
        # 初始 strategy 文本（显式传入优先，否则读 .env）。None=未设置（走各
        # 模式默认）；非 None（含空串）=显式设置：非空时替代默认起始 prompt，
        # 显式空串 = 强制空起始策略（classic 空 strategy / gepa、npo 起点
        # 不再兜底 _default_prompt()）。CLI 传空白字符串按"显式空"处理，
        # 不折叠回默认。注入后 Phase 0 基线、classic 反思、cross_aware_gen
        # 的 pattern 提示（strategy_text 注入点读 task_lm.strategy.text）
        # 自动感知新起点。
        self.initial_prompt = (cfg.initial_prompt or None
                               if initial_prompt is None
                               else str(initial_prompt).strip())
        if self.initial_prompt is not None:
            self.task_lm.strategy = Strategy(text=self.initial_prompt, version=0)
        # STEVE 正则化验证门控（仅 gepa 模式生效；npo 模式下警告并忽略——
        # NPO 的哲学是无接受门控、无条件进链，加门控就不是 NPO 了）
        self.regularized_verify = (cfg.regularized_verify
                                   if regularized_verify is None
                                   else bool(regularized_verify))
        # NPO 滑动窗口 W（仅 npo 模式生效）
        self.npo_window = (cfg.npo_window if npo_window is None
                           else max(1, int(npo_window)))
        # GEPA 模式：prompt 被拒绝时是否仍提取 patterns（默认 False）
        self.extract_patterns_on_reject = (cfg.extract_patterns_on_reject
                                           if extract_patterns_on_reject is None
                                           else bool(extract_patterns_on_reject))
        # 匹配模式链：单模式或加号链（llm+random+none）。引擎任意时刻只按
        # 一个模式工作（self.test_match_method）；链由 main 的评测循环逐段
        # 切换。none = 不注入 pattern 且关动态学习（纯策略硬答）。
        self.test_match_methods = parse_match_methods(
            test_match_method or cfg.test_match_method)
        self.test_match_method = self.test_match_methods[0]
        self.llm_match_recall_k = cfg.llm_match_recall_k
        self.random_match_recall_n = cfg.random_match_recall_n
        # random 模式的抽样 rng：用 seed 派生，保证同 seed 可复现
        self._random_match_rng = random.Random(seed)
        self.match_threshold = match_threshold
        self.top_k = top_k
        self.dynamic_learning = dynamic_learning
        self.evo_mode = evo_mode
        self.train_retrieve_ctx = train_retrieve_ctx
        self.max_metric_calls = max_metric_calls
        self.minibatch_size = minibatch_size
        self.max_prompt_length = max_prompt_length
        self.seed = seed

    def _kb_pattern_texts(self) -> list[str]:
        """KB 已有规律文本列表（cross_aware_gen 注入用；关闭时调用方不传）。"""
        return [e.text for e in self.kb.examples if e.permanent]

    def set_dataset(self, dataset: str, gepa_split: bool = False) -> None:
        """绑定数据集：把对应 evaluate_answer 注入 TaskLM.judger，
        并把该数据集的输出格式指令注入 TaskLM.dataset_format。

        dataset: gsm8k / math / math500 / aime / hotpotqa / ifbench / livebench /
        pupa，或混合 "a+b"（恰好 2 个）。判分逻辑复用
        openai_api_test 中已验证的函数，保证与基线一致。

        混合数据集：为每个成员数据集注册 judger / 格式指令 / 答案类型
        （TaskLM.dataset_judgers / dataset_formats / dataset_answer_types），
        TaskLM.run 按样本的 dataset 标签逐题分派；单数据集默认字段取第一个
        成员（供无标签调用路径兜底，如 demo）。

        gepa_split: True 时对格式注入仅 aime 有差别（用 ### 答案格式，对齐
        GEPA init_dataset）；划分侧的 gepa_split 逻辑在 datasets.load 内。
        """
        from .datasets import _import_eval
        from .llm import DATASET_FORMAT_INSTRUCTIONS, DATASET_ANSWER_TYPES

        def _fmt(name: str) -> str:
            key = "aime_gepa" if (name == "aime" and gepa_split) else name
            return DATASET_FORMAT_INSTRUCTIONS.get(key, "")

        # 每次绑定先清空混合映射（防止上次运行的残留）
        self.task_lm.dataset_judgers = {}
        self.task_lm.dataset_formats = {}
        self.task_lm.dataset_answer_types = {}

        if "+" in dataset:
            names = [n.strip() for n in dataset.split("+") if n.strip()]
            for nm in names:
                judger, _ = _import_eval(nm)
                self.task_lm.dataset_judgers[nm] = judger
                self.task_lm.dataset_formats[nm] = _fmt(nm)
                self.task_lm.dataset_answer_types[nm] = \
                    DATASET_ANSWER_TYPES.get(nm, "exact")
            # 单数据集默认字段 = 第一个成员（无标签路径兜底）
            first = names[0]
            self.task_lm.judger = self.task_lm.dataset_judgers[first]
            self.task_lm.dataset_format = self.task_lm.dataset_formats[first]
            self.task_lm.dataset_answer_type = \
                self.task_lm.dataset_answer_types[first]
            return

        judger, _ = _import_eval(dataset)
        self.task_lm.judger = judger
        self.task_lm.dataset_format = _fmt(dataset)
        # 注入数据集答案类型：verifiable/redaction 让 run()/_parse_output 对
        # 完整回答判分（不做答案抽取）。
        self.task_lm.dataset_answer_type = DATASET_ANSWER_TYPES.get(dataset, "exact")

    # ===================================================================
    # 阶段一：训练与反思迭代
    # ===================================================================

    def train_and_reflect(
        self,
        train_set: list[TrainSample],
        n_iters: int = 3,
        candidates_per_iter: int = 2,
        verbose: bool = True,
        val_set: list[TrainSample] | None = None,
    ) -> list[dict]:
        """训练闭环。按 evo_mode 分流。返回每轮历史记录。

        val_set: GEPA/NPO 模式的接受判据与 Pareto 评估集（GEPA 协议：
        训练在 train_set 上 rollout，候选是否更优由 val_set 表现决定）。
        None 时退化为旧行为——从 train_set 内切 1/4 当内部 val。
        """
        if self.evo_mode == "gepa":
            return self._train_gepa(train_set, verbose, val_set=val_set)
        if self.evo_mode == "npo":
            return self._train_npo(train_set, n_iters, verbose, val_set=val_set)
        return self._train_classic(train_set, n_iters, candidates_per_iter, verbose)

    def _train_classic(
        self,
        train_set: list[TrainSample],
        n_iters: int,
        candidates_per_iter: int,
        verbose: bool,
    ) -> list[dict]:
        """Classic training loop: full-train run -> reflect -> evolve strategy."""
        history: list[dict] = []
        for it in range(1, n_iters + 1):
            if verbose:
                print(f"\n=== Train iteration {it}/{n_iters} ===")

            traces: list[Trace] = []
            for sample in train_set:
                ctx_examples = []
                if self.train_retrieve_ctx:
                    ctx_examples = self.kb.retrieve(
                        sample.query or sample.problem,
                        k=self.top_k, threshold=self.match_threshold
                    )
                trace = self.task_lm.run(
                    sample.problem,
                    context_examples=ctx_examples,
                    gold_answer=sample.answer,
                    answer_type=sample.answer_type,
                    sample_dataset=sample.dataset,
                    query=sample.query,
                )
                traces.append(trace)

            short_patterns, long_strategy = self.reflection_lm.reflect(
                traces,
                strategy_text=(self.task_lm.strategy.text
                               if self.cross_aware_gen else None),
                kb_patterns=(self._kb_pattern_texts()
                             if self.cross_aware_gen else None),
            )

            patterns_before = len(self.kb.examples)
            self.kb.add_patterns(short_patterns)
            patterns_after = len(self.kb.examples)

            best_strategy = self._evolve_strategy(
                long_strategy, traces, train_set, candidates_per_iter
            )
            self.kb.update_strategy(best_strategy)
            self.task_lm.update_strategy(best_strategy)

            acc = (sum(t.result.correct for t in traces) / len(traces)
                   if traces else 0.0)
            record = {
                "iteration": it, "evo_mode": "classic",
                "accuracy": acc,
                "new_patterns": len(short_patterns),
                "patterns_total": patterns_after,
                "patterns_added": patterns_after - patterns_before,
                "strategy_version": best_strategy.version,
                "strategy_score": best_strategy.score,
                "strategy_text": best_strategy.text,
            }
            history.append(record)

            if verbose:
                print(f"  Accuracy this round: {acc:.2%}")
                print(f"  New patterns: {len(short_patterns)}"
                      f" (total {len(self.kb.examples)})")
                print(f"  Strategy version: v{best_strategy.version}")
        return history

    def _evolve_strategy(
        self,
        reflected_strategy: Strategy,
        traces: list[Trace],
        train_set: list[TrainSample],
        n_candidates: int,
    ) -> Strategy:
        """策略迭代核心：候选生成 → 在训练子集上打分 → 保留最优。

        真实实现可在此引入 GEPA 式 Pareto 前沿筛选；本阶段用简单最高分。
        """
        # 候选 = 反思产出的策略 + TaskLM 基于反馈的若干变体
        candidates: list[Strategy] = [reflected_strategy]
        feedback = f"Accuracy this round: {sum(t.result.correct for t in traces)}/{len(traces)}"
        candidates += self.task_lm.mutate(feedback, candidates=n_candidates)

        # 在训练子集上打分每个候选（临时换上候选策略跑一个子集）
        best, best_score = reflected_strategy, -1.0
        original_strategy = self.task_lm.strategy
        eval_subset = train_set[: max(1, len(train_set) // 3)]
        for cand in candidates:
            self.task_lm.update_strategy(cand)
            cand_traces = [
                self.task_lm.run(
                    s.problem,
                    gold_answer=s.answer,
                    answer_type=s.answer_type,
                    sample_dataset=s.dataset,
                    query=s.query,
                )
                for s in eval_subset
            ]
            cand_score = sum(self.task_lm.score(t) for t in cand_traces) / len(cand_traces)
            cand.score = cand_score
            if cand_score > best_score:
                best, best_score = cand, cand_score

        # 恢复（train_and_reflect 主循环会用 best 统一更新）
        self.task_lm.update_strategy(original_strategy)
        return best

    # -------------------------------------------------------------------
    # GEPA 辅助方法（_train_gepa 内部使用）
    # -------------------------------------------------------------------

    def _run_minibatch(self, strategy: Strategy,
                       minibatch: list[TrainSample]) -> list[Trace]:
        """Temporarily swap in strategy, run minibatch, restore. Returns traces.

        train_retrieve_ctx controls whether KB patterns are retrieved as context.
        gold_answer is injected into trace.context for diagnostic feedback.
        """
        original = self.task_lm.strategy
        self.task_lm.update_strategy(strategy)
        traces: list[Trace] = []
        for sample in minibatch:
            ctx_examples = []
            if self.train_retrieve_ctx:
                ctx_examples = self.kb.retrieve(
                    sample.query or sample.problem,
                    k=self.top_k, threshold=self.match_threshold
                )
            trace = self.task_lm.run(
                sample.problem,
                context_examples=ctx_examples,
                gold_answer=sample.answer,
                answer_type=sample.answer_type,
                sample_dataset=sample.dataset,
                query=sample.query,
            )
            # inject gold_answer into context for reflect_gepa diagnostic feedback
            trace.context["gold_answer"] = sample.answer
            traces.append(trace)
        self.task_lm.update_strategy(original)
        return traces

    def _eval_candidate(self, strategy: Strategy,
                        val_subset: list[TrainSample]) -> list[float]:
        """Run strategy on val_subset, return per-sample 1.0/0.0 scores."""
        original = self.task_lm.strategy
        self.task_lm.update_strategy(strategy)
        scores: list[float] = []
        for sample in val_subset:
            trace = self.task_lm.run(
                sample.problem,
                context_examples=[],  # val eval: no KB context, pure strategy
                gold_answer=sample.answer,
                answer_type=sample.answer_type,
                sample_dataset=sample.dataset,
                query=sample.query,
            )
            scores.append(1.0 if trace.result.correct else 0.0)
        self.task_lm.update_strategy(original)
        return scores

    # -------------------------------------------------------------------
    # GEPA 核心训练循环
    # -------------------------------------------------------------------

    def _train_gepa(self, train_set: list[TrainSample],
                    verbose: bool,
                    val_set: list[TrainSample] | None = None) -> list[dict]:
        """GEPA-style training: Pareto front + minibatch + budget + keep-better.

        Mirrors gepa_aime_v3.py main loop. KB coexists: short patterns from
        reflection are added to KB alongside the Pareto candidate pool.

        val_set: GEPA 协议的验证集——minibatch（train_pool 采样）上的严格改进
        预筛通过后，候选在全量 val_set 上评估并更新 per-instance Pareto 前沿，
        "更优"判定即基于 val_set 分数。None 时退化为旧行为（train 内切 1/4）。
        """
        import random
        from .pareto import build_pareto_fronts, select_candidate_from_pareto_front

        if verbose:
            print("[Info] GEPA mode is budget-controlled (max_metric_calls); n_iters is ignored.")

        rng = random.Random(self.seed)
        if val_set:
            # GEPA 协议：train 全量做 minibatch 池，val 做接受判据/Pareto 评估
            val_for_pareto = list(val_set)
            train_pool = list(train_set)
            if verbose:
                print(f"[Split] GEPA protocol: train_pool={len(train_pool)}"
                      f" (minibatch source), val={len(val_for_pareto)}"
                      f" (acceptance/Pareto)")
        else:
            # 旧行为：train 内切 1/4 当内部 Pareto 验证（val 留给 main.py 终评）
            n_val_internal = max(1, len(train_set) // 4)
            val_for_pareto = train_set[:n_val_internal]
            train_pool = train_set[n_val_internal:]
            if not train_pool:
                train_pool = list(train_set)  # degenerate: all used as both
        n_val = len(val_for_pareto)
        budget_used = 0
        history: list[dict] = []

        # Step 1: initialize candidate pool
        # 显式设置过 initial_prompt（含空串）则原样使用（空=无策略纯格式指令）；
        # 否则回退现有 strategy 或通用兜底。
        if self.initial_prompt is not None:
            init_text = self.initial_prompt
        else:
            init_text = self.task_lm.strategy.text or _default_prompt()
        candidates: list[Strategy] = [Strategy(text=init_text, version=0)]
        candidates[0].val_scores = self._eval_candidate(candidates[0], val_for_pareto)
        candidates[0].score = sum(candidates[0].val_scores) / n_val
        budget_used += n_val
        pareto_fronts = build_pareto_fronts(
            [c.val_scores for c in candidates], n_val)
        best_idx, best_score = 0, candidates[0].score

        # STEVE Regularized Verification: preservation set = val samples the
        # initial candidate already solves; later candidates must not regress
        # on it (gate check at step 2g). Empty set -> gate is vacuous.
        pres_idx: list[int] = []
        if self.regularized_verify:
            pres_idx = [i for i, s in enumerate(candidates[0].val_scores)
                        if s >= 1.0]
            if verbose:
                print(f"[Gate] Regularized verification ON: preservation set"
                      f" {len(pres_idx)}/{n_val}")
                if not pres_idx:
                    print("[Gate] WARNING: preservation set empty"
                          " (base solves 0 val samples); gate is vacuous.")

        if verbose:
            print(f"[Init] Base candidate val score: {best_score:.2%}"
                  f" ({n_val} calls)")
            print(f"[Budget] Used: {budget_used}/{self.max_metric_calls}")

        # Step 2: budget-controlled main loop
        while budget_used < self.max_metric_calls:
            iteration = len(history) + 1
            if verbose:
                print(f"\n=== GEPA iteration {iteration}"
                      f" (budget {budget_used}/{self.max_metric_calls}) ===")

            try:
                # 2a) Pareto select parent
                scores_map = {i: c.score for i, c in enumerate(candidates)}
                parent_idx = select_candidate_from_pareto_front(
                    pareto_fronts, scores_map, rng)
                parent = candidates[parent_idx]
                if verbose:
                    print(f"[Select] Parent: candidate #{parent_idx}"
                          f" (val={parent.score:.2%})")

                # 2b) minibatch sample
                mb_size = min(self.minibatch_size, len(train_pool))
                minibatch = rng.sample(train_pool, mb_size)

                # 2c) parent runs minibatch (with traces)
                old_traces = self._run_minibatch(parent, minibatch)
                budget_used += mb_size
                old_sum = sum(t.result.correct for t in old_traces)
                if all(t.result.correct for t in old_traces):
                    if verbose:
                        print("[Skip] All minibatch correct, skipping.")
                    continue
                if verbose:
                    print(f"[Eval] Parent minibatch:"
                          f" {old_sum}/{len(minibatch)}"
                          f" ({mb_size} calls)")

                # 2d) reflection -> new strategy text
                new_text = self.reflection_lm.reflect_gepa(
                    parent, old_traces, iteration,
                    kb_patterns=(self._kb_pattern_texts()
                                 if self.cross_aware_gen else None))
                new_text = _clean_markdown(new_text)
                if not new_text or new_text == parent.text:
                    if verbose:
                        print("[Reject] Reflection empty or identical.")
                    continue
                if len(new_text) > self.max_prompt_length:
                    if verbose:
                        print(f"[Reject] Too long ({len(new_text)}"
                              f" > {self.max_prompt_length}).")
                    continue

                # 2e) new candidate runs same minibatch
                new_strat = Strategy(
                    text=new_text, version=len(candidates),
                    parent_idx=parent_idx)
                new_traces = self._run_minibatch(new_strat, minibatch)
                budget_used += mb_size
                new_sum = sum(t.result.correct for t in new_traces)

                # 2f) strict improvement acceptance
                if new_sum <= old_sum:
                    if verbose:
                        print(f"[Reject] No improvement"
                              f" ({new_sum} <= {old_sum}).")
                    # 从被拒绝的候选中仍提取 patterns（如果启用）
                    if self.extract_patterns_on_reject:
                        patterns, _ = self.reflection_lm.reflect(
                            old_traces + new_traces,
                            strategy_text=(parent.text
                                           if self.cross_aware_gen else None),
                            kb_patterns=(self._kb_pattern_texts()
                                         if self.cross_aware_gen else None),
                        )
                        self.kb.add_patterns(patterns)
                        if verbose:
                            print(f"  [Pattern] Extracted {len(patterns)} patterns"
                                  f" from rejected candidate")
                    continue

                # 2g) accept -> full val eval -> gate -> update Pareto
                new_strat.val_scores = self._eval_candidate(
                    new_strat, val_for_pareto)
                budget_used += n_val
                new_strat.score = sum(new_strat.val_scores) / n_val

                # STEVE gate (Algorithm 1, lines 17-19): accept only if
                #   Improvement - lambda_t * max(0, Regression) > 0
                # Improvement = 1/b * (new_sum - old_sum): normalized hard-batch
                #   gain of the candidate vs the parent (SRO's minibatch is the
                #   hard-case batch; step 2f already enforces it > 0).
                # Regression = 1/k * (#preservation samples lost): fraction of
                #   the preservation set the new candidate fails to keep.
                # lambda_t = 1.5 + 0.1*t (STEVE default schedule), t counts
                #   accepted iterations, so the gate gets stricter over time.
                gate_lambda = gate_reg = None
                if self.regularized_verify and pres_idx:
                    lam = 1.5 + 0.1 * (iteration - 1)
                    new_pres = [new_strat.val_scores[i] for i in pres_idx]
                    reg = sum(1 for s in new_pres if s < 1.0)
                    improvement = (new_sum - old_sum) / len(minibatch)
                    regression = reg / len(pres_idx)
                    gate_lambda, gate_reg = lam, regression
                    if improvement - lam * max(0.0, regression) <= 0:
                        if verbose:
                            print(f"[Gate] Reject: improvement {improvement:.2f}"
                                  f" - {lam:.1f} * regression {regression:.2f}"
                                  f" ({reg}/{len(pres_idx)} lost) <= 0")
                        # 从被拒绝的候选中仍提取 patterns（如果启用）
                        if self.extract_patterns_on_reject:
                            patterns, _ = self.reflection_lm.reflect(
                                old_traces + new_traces,
                                strategy_text=(new_strat.text
                                               if self.cross_aware_gen else None),
                                kb_patterns=(self._kb_pattern_texts()
                                             if self.cross_aware_gen else None),
                            )
                            self.kb.add_patterns(patterns)
                            if verbose:
                                print(f"  [Pattern] Extracted {len(patterns)} patterns"
                                      f" from gate-rejected candidate")
                        continue
                    if verbose:
                        print(f"[Gate] Pass: improvement {improvement:.2f},"
                              f" regressions {reg}/{len(pres_idx)},"
                              f" lambda {lam:.1f}")
                candidates.append(new_strat)
                pareto_fronts = build_pareto_fronts(
                    [c.val_scores for c in candidates], n_val)
                if verbose:
                    print(f"[Accept] Candidate #{len(candidates) - 1}"
                          f" val={new_strat.score:.2%}")
                if new_strat.score > best_score:
                    best_idx = len(candidates) - 1
                    best_score = new_strat.score
                    if verbose:
                        print(f"  * New best! ({best_score:.2%})")

                # 2h) short patterns from reflection -> KB (coexistence)
                patterns, _ = self.reflection_lm.reflect(
                    old_traces + new_traces,
                    strategy_text=(new_strat.text
                                   if self.cross_aware_gen else None),
                    kb_patterns=(self._kb_pattern_texts()
                                 if self.cross_aware_gen else None),
                )
                self.kb.add_patterns(patterns)

                history.append({
                    "iteration": iteration, "evo_mode": "gepa",
                    "parent_idx": parent_idx,
                    "old_minibatch": old_sum, "new_minibatch": new_sum,
                    "new_val_score": new_strat.score,
                    "accepted": True, "budget_used": budget_used,
                    "strategy_version": new_strat.version,
                    "strategy_text": new_strat.text,
                    # STEVE gate trace (None when gate off / vacuous)
                    "gate_lambda": gate_lambda, "gate_regression": gate_reg,
                })

            except Exception as e:
                if verbose:
                    print(f"[Error] iteration {iteration}: {e}")
                    import traceback
                    traceback.print_exc()
                break

        # Step 3: best candidate updates TaskLM
        best = candidates[best_idx]
        self.kb.update_strategy(best)
        self.task_lm.update_strategy(best)
        if verbose:
            print(f"\n[Done] Best candidate #{best_idx}"
                  f" val={best_score:.2%}, budget"
                  f" {budget_used}/{self.max_metric_calls}")
        return history

    # -------------------------------------------------------------------
    # NPO 核心训练循环
    # -------------------------------------------------------------------

    def _train_npo(self, train_set: list[TrainSample], n_iters: int,
                   verbose: bool,
                   val_set: list[TrainSample] | None = None) -> list[dict]:
        """NPO-style training (arXiv:2608.27266 Algorithm 1): single lineage,
        sliding-window teacher feedback, NO acceptance gate.

        Differences from GEPA mode (by design, faithful to the paper):
        - one prompt lineage, no candidate pool / Pareto / parent selection
        - every revision is unconditionally chained in, even if val drops
          (teacher sees the drop in its sliding window and can self-correct)
        - per-iteration val eval is needed for the final best-on-val pick
          (paper Figure 4 "per-iter val"); budget = n_iters * (mb + n_val)
        - MAX_METRIC_CALLS is ignored (NPO's budget semantics is iterations Y)

        SRO-specific additions (deviations from the paper, documented):
        - KB coexistence: short patterns from each minibatch go to KB, same
          as gepa mode (pure-NPO baseline: disable via TRAIN_RETRIEVE_CTX /
          TEST_MATCH_METHOD=none)
        - MAX_PROMPT_LENGTH guard: revision too long -> skip this round,
          lineage keeps P(i) (paper has no length cap; prompts grow freely)
        - REGULARIZED_VERIFY is ignored here (warned in train_and_reflect)
        """
        import random
        from collections import deque

        rng = random.Random(self.seed)
        if val_set:
            # Same convention as gepa mode: dedicated val = per-iter eval set,
            # full train = minibatch pool.
            val_subset = list(val_set)
            train_pool = list(train_set)
        else:
            # Legacy: first 1/4 of train = internal validation, rest = pool.
            n_val_internal = max(1, len(train_set) // 4)
            val_subset = train_set[:n_val_internal]
            train_pool = train_set[n_val_internal:]
            if not train_pool:
                train_pool = list(train_set)
        n_val = len(val_subset)

        if verbose and self.regularized_verify:
            print("[Warn] REGULARIZED_VERIFY is GEPA-only (NPO has no"
                  " acceptance gate by design); ignored.")

        # Window of (Strategy, traces, val_score), oldest first, maxlen=W
        window: deque = deque(maxlen=self.npo_window)

        # 同 gepa：显式设置过 initial_prompt（含空串）原样使用，不兜底。
        if self.initial_prompt is not None:
            init_text = self.initial_prompt
        else:
            init_text = self.task_lm.strategy.text or _default_prompt()
        current = Strategy(text=init_text, version=0)
        current.val_scores = self._eval_candidate(current, val_subset)
        current.score = sum(current.val_scores) / n_val
        best, best_score = current, current.score
        budget_used = n_val

        if verbose:
            print(f"[Init] P(0) val score: {best_score:.2%}"
                  f" ({n_val} calls) | window W={self.npo_window}")

        history: list[dict] = []
        for it in range(1, n_iters + 1):
            if verbose:
                print(f"\n=== NPO iteration {it}/{n_iters}"
                      f" (rollouts used {budget_used}) ===")
            try:
                # 1) sample minibatch, 2) run student, collect traces+rewards
                mb_size = min(self.minibatch_size, len(train_pool))
                minibatch = rng.sample(train_pool, mb_size)
                traces = self._run_minibatch(current, minibatch)
                budget_used += mb_size
                mb_ok = sum(t.result.correct for t in traces)
                window.append((current, traces, current.score))
                if verbose:
                    print(f"[Rollout] Minibatch {mb_ok}/{mb_size}"
                          f" ({mb_size} calls)")

                # 3-4) teacher revision from sliding-window feedback
                new_text = self.reflection_lm.reflect_npo(
                    list(window),
                    kb_patterns=(self._kb_pattern_texts()
                                 if self.cross_aware_gen else None))
                new_text = _clean_markdown(new_text)
                if not new_text or new_text == current.text:
                    if verbose:
                        print("[Skip] Revision empty or identical;"
                              " lineage keeps current version.")
                    continue
                if len(new_text) > self.max_prompt_length:
                    if verbose:
                        print(f"[Skip] Revision too long ({len(new_text)}"
                              f" > {self.max_prompt_length}); lineage keeps"
                              f" current version.")
                    continue

                # 5) unconditionally chain in the new version (NO gate),
                #    then per-iter val eval for the best-on-val pick
                nxt = Strategy(text=new_text, version=len(history) + 1,
                               parent_version=current.version)
                nxt.val_scores = self._eval_candidate(nxt, val_subset)
                budget_used += n_val
                nxt.score = sum(nxt.val_scores) / n_val
                is_best = nxt.score > best_score
                if is_best:
                    best, best_score = nxt, nxt.score
                current = nxt
                if verbose:
                    print(f"[Chain] P(v{nxt.version}) val={nxt.score:.2%}"
                          f" ({n_val} calls){' * new best' if is_best else ''}")

                # 6) KB coexistence: short patterns from this minibatch
                patterns, _ = self.reflection_lm.reflect(
                    traces,
                    strategy_text=(current.text
                                   if self.cross_aware_gen else None),
                    kb_patterns=(self._kb_pattern_texts()
                                 if self.cross_aware_gen else None),
                )
                self.kb.add_patterns(patterns)

                history.append({
                    "iteration": it, "evo_mode": "npo",
                    "mb_correct": mb_ok, "mb_size": mb_size,
                    "new_val_score": nxt.score,
                    "is_best": is_best, "budget_used": budget_used,
                    "strategy_version": nxt.version,
                    "strategy_text": nxt.text,
                })
            except Exception as e:
                if verbose:
                    print(f"[Error] iteration {it}: {e}")
                    import traceback
                    traceback.print_exc()
                break

        # best-on-val updates TaskLM + KB
        self.kb.update_strategy(best)
        self.task_lm.update_strategy(best)
        if verbose:
            print(f"\n[Done] Best version v{best.version}"
                  f" val={best_score:.2%}, rollouts used {budget_used}")
        return history

    # ===================================================================
    # 阶段二：测试与推理
    # ===================================================================

    def run_eval_no_patterns(self, val: list[TrainSample],
                             label: str = "Phase 2b") -> list[dict]:
        """关 pattern 注入和动态学习的单遍评测，跑完恢复原状态。

        off 模式用作 Phase 2b 对照组（同 strategy 重测，隔离 pattern 注入
        的净贡献）；rl_only 模式借它做 strategy_only / empty_strategy 两段
        单遍评测——调用方传 label 区分打印标签，避免两段都打
        "[Phase 2b] no-pattern rerun" 被误读成同一段跑了两次。
        """
        saved_method, saved_dyn = self.test_match_method, self.dynamic_learning
        self.test_match_method = "none"
        self.dynamic_learning = False
        try:
            results = []
            correct = 0
            for i, sample in enumerate(val, 1):
                trace = self.task_lm.run(
                    sample.problem, gold_answer=sample.answer,
                    answer_type=sample.answer_type,
                    sample_dataset=sample.dataset, query=sample.query)
                ok = trace.result.correct
                correct += ok
                row = {
                    "index": i,
                    "problem": sample.problem,
                    "prediction": trace.result.answer,
                    "gold": sample.answer,
                    "correct": bool(ok),
                    "dataset": sample.dataset,
                }
                if "containment_correct" in trace.context:
                    row["containment_correct"] = trace.context["containment_correct"]
                results.append(row)
        finally:
            self.test_match_method = saved_method
            self.dynamic_learning = saved_dyn
        acc = correct / len(val) if val else 0.0
        if label == "Phase 2b":      # off 模式的旧标签，保持日志兼容
            print(f"[Phase 2b] no-pattern rerun: {correct}/{len(val)} = {acc:.2%}")
        else:
            print(f"[{label}] no-pattern single pass: {correct}/{len(val)} = {acc:.2%}")
        return results

    def run_initial_baseline(self, val: list[TrainSample]) -> list[dict]:
        """初始 prompt 基线：训练前用当前（初始）策略直接硬答 val。

        不检索 KB、不动态学习——衡量"零训练的初始 prompt"水平，
        与 Phase 2 最终成绩之差即 SRO 全流程的提升量。
        只应在 train_and_reflect 之前调用（此后策略已被进化污染）。
        必须在 set_dataset 之后调用（判分走同一 judger，保证可比）。
        """
        results: list[dict] = []
        correct = 0
        for i, sample in enumerate(val, 1):
            trace = self.task_lm.run(
                sample.problem, gold_answer=sample.answer,
                answer_type=sample.answer_type,
                sample_dataset=sample.dataset, query=sample.query)
            ok = trace.result.correct
            correct += ok
            row = {
                "index": i,
                "problem": sample.problem,
                "prediction": trace.result.answer,
                "gold": sample.answer,
                "correct": bool(ok),
            }
            if "containment_correct" in trace.context:
                row["containment_correct"] = trace.context["containment_correct"]
            results.append(row)
        acc = correct / len(val) if val else 0.0
        print(f"\n[Phase 0] initial-prompt baseline: {correct}/{len(val)} = {acc:.2%}")
        return results

    def _llm_match(self, question: str) -> list:
        """LLM 匹配：向量粗召回 top-recall_k → LLM 判断适用性 → 取前 top_k 条。

        失败兜底：LLM 调用失败 / 输出解析失败 / 占位模式（无 key）→
        回落纯 vector 匹配（match_threshold），保证测试不崩。
        LLM 判全部不适用 → 返回 []，正常走 miss 分支。
        """
        # 粗召回：最宽松阈值（-1.0），纯按相似度排序取 top recall_k；
        # 适用性交给 LLM 判断，召回阶段不做质量过滤
        candidates = self.kb.retrieve(question, k=self.llm_match_recall_k,
                                      threshold=-1.0)
        if not candidates:
            return []
        indices = self.reflection_lm.judge_pattern_matches(question, candidates)
        if indices is None:
            # LLM 不可用/解析失败 → 回落 vector 匹配
            return self.kb.retrieve(question, k=self.top_k,
                                    threshold=self.match_threshold)
        # 按 LLM 选中下标取规律，保持粗召回的相似度序，最多 top_k 条
        return [candidates[i] for i in indices[: self.top_k]]

    def _random_match(self, question: str) -> list:
        """random 匹配（消融用）：向量粗召回 top-random_match_recall_n →
        无任何适用性判据，从中随机抽 top_k 条。

        与 llm 模式相同的粗召回（threshold=-1.0，不做质量过滤），区别只在
        第二阶段：llm 用 judge 精选，random 用无放回随机抽样。
        用于回答"命中收益来自 LLM 判适用性，还是仅仅来自注入了 pattern"。
        抽样用 self._random_match_rng（seed 派生），同 seed 同题库顺序可复现。
        """
        candidates = self.kb.retrieve(question, k=self.random_match_recall_n,
                                      threshold=-1.0)
        if not candidates:
            return []
        k = min(self.top_k, len(candidates))
        return self._random_match_rng.sample(candidates, k)

    def inference(self, question: str, verbose: bool = False,
                  sample: Optional[TrainSample] = None) -> tuple[str, dict]:
        """测试推理，含命中/不匹配两条分支。

        返回 (answer, meta)，meta 记录走了哪条分支、命中了哪些规律。
        miss 时：若 dynamic_learning 开启则走动态学习，否则直接硬答。

        sample: 可选原始样本（混合数据集必传）——用其 dataset 标签逐题
        分派格式指令/判分器，并用 answer_type 保证 verifiable/redaction
        类任务对完整回答判分。None 时行为与旧版一致（单数据集字段兜底）。
        """
        sd = sample.dataset if sample is not None else ""
        at = sample.answer_type if sample is not None else None
        # 检索/匹配用短文本（HotpotQA 的 problem 含十段文档，全文嵌入
        # 会被文档内容淹没）；作答仍用完整 problem
        match_text = (sample.query or question) if sample is not None else question
        # ---- 匹配机制：按 test_match_method 分发（none=不注入）----
        if self.test_match_method == "llm":
            hits = self._llm_match(match_text)
        elif self.test_match_method == "random":
            hits = self._random_match(match_text)
        elif self.test_match_method == "none":
            hits = []
        else:
            hits = self.kb.retrieve(match_text, k=self.top_k,
                                    threshold=self.match_threshold)
        hit = bool(hits)

        meta: dict = {"branch": "match" if hit else "miss",
                      "matched_examples": [e.text[:40] for e in hits]}

        if hit:
            # ===== 命中分支：例子 + 长期策略 → TaskLM =====
            trace = self.task_lm.run(question, context_examples=hits,
                                     answer_type=at, sample_dataset=sd,
                                     query=sample.query if sample is not None else "")
            answer = trace.result.answer
            meta["dynamic_added"] = False
            if verbose:
                print(f"[MATCH] hit {len(hits)} patterns -> answering directly")
        elif self.dynamic_learning and self.test_match_method != "none":
            # ===== 不匹配分支：动态学习机制（none 模式不走：纯策略硬答）=====
            answer, trace = self._dynamic_learning(question, meta, verbose,
                                                   sample=sample)
        else:
            # ===== 不匹配且关闭动态学习：直接用长期策略硬答 =====
            trace = self.task_lm.run(question, context_examples=[],
                                     answer_type=at, sample_dataset=sd,
                                     query=sample.query if sample is not None else "")
            answer = trace.result.answer
            meta["dynamic_added"] = False
            if verbose:
                print("[MISS] dynamic learning OFF -> answering directly with strategy only")

        # 清理本轮临时规律，避免污染下一题
        self.kb.drop_tentative()
        meta["raw"] = trace.trajectory
        return answer, meta

    def _dynamic_learning(
        self, question: str, meta: dict, verbose: bool,
        sample: Optional[TrainSample] = None,
    ) -> tuple[str, Trace]:
        """不匹配时的动态学习：临时归纳规律→临时入库→第二轮测试。

        架构图中标注"待考虑"的部分：本阶段实现为可选的临时归纳，
        默认不永久入库（drop_tentative 会在 inference 末尾清掉）。
        """
        # 1) ReflectionLM 从该问题临时归纳一条规律
        new_pattern = self.reflection_lm.extract_pattern_from_question(
            (sample.query or question) if sample is not None else question)

        # 2) 临时入库（permanent=False，不污染长期规律池）
        self.kb.tentative_add(new_pattern)

        # 3) 第二轮测试：用长期策略 + 这条临时规律重新检索并回答
        if verbose:
            print("[MISS] dynamic learning triggered: induce temporary pattern -> second-round attempt")
        if self.test_match_method != "none":
            hits = self.kb.retrieve(
                (sample.query or question) if sample is not None else question,
                k=self.top_k, threshold=0.0)  # 临时放宽，确保取到刚加的
        else:
            hits = []  # none 模式：规律照归纳入 KB，但不注入 context
        trace = self.task_lm.run(
            question, context_examples=hits,
            answer_type=sample.answer_type if sample is not None else None,
            sample_dataset=sample.dataset if sample is not None else "",
            query=sample.query if sample is not None else "")

        meta["dynamic_added"] = True
        meta["tentative_pattern"] = new_pattern.text[:40]
        return trace.result.answer, trace
