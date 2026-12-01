# -*- coding: utf-8 -*-
"""判分回归测试：26.12.1-reps/report_grading_audit.md 的构造样例。

覆盖审计 §3.2（GSM8K 16 种收尾写法）、§4.2（MATH 等价形式 19+2 对）、
§5.2（AIME 占位行 / 算式终答 / 截断假阳性）、§6.4（HotpotQA 抽取错配
与双口径），以及抽取层的新规则（标题行取下一非空行、占位符 <integer>、
截断守卫）。判分函数每次改动都跑本文件：

    python tests/test_grading.py

纯字符串处理，不联网、不用 GPU、不 import 重依赖。
"""
from __future__ import annotations

import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")

from sro.grading import (evaluate_aime, evaluate_gsm8k, evaluate_hotpotqa,
                         evaluate_math, hotpotqa_containment_match,
                         hotpotqa_em)
from sro.llm import TaskLM

extract = TaskLM.extract_answer
FAILS: list[str] = []


def check(name: str, got, want) -> None:
    if got != want:
        FAILS.append(f"{name}: got {got!r}, want {want!r}")


def judge(dataset_judger, raw: str, gold: str) -> bool:
    """整条管线：抽取 → 比较（与 TaskLM._parse_output 的路径一致）。"""
    return dataset_judger(extract(raw), gold)


# ---------------------------------------------------------------------------
# §3.2 GSM8K：16 种收尾写法（gold = 3450，除注明外）
# ---------------------------------------------------------------------------
G = evaluate_gsm8k
check("gsm8k plain", judge(G, "Answer: 3450", "3450"), True)
check("gsm8k newline", judge(G, "Answer:\n3450", "3450"), True)
check("gsm8k bold label", judge(G, "**Answer:** 3450", "3450"), True)
check("gsm8k currency", judge(G, "Answer: $3,450.", "3450"), True)
check("gsm8k fraction", judge(G, "Answer: 3/4", "0.75"), True)
check("gsm8k hashes", judge(G, "#### 3450", "3450"), True)
check("gsm8k heading+answer", judge(G, "### Final Answer:\nAnswer: 3450", "3450"), True)
check("gsm8k heading blank+answer", judge(G, "Final answer:\n\nAnswer: 3450", "3450"), True)
check("gsm8k thus+answer", judge(G, "Thus, the answer is:\n\nAnswer: 3450", "3450"), True)
check("gsm8k inline is", judge(G, "The final answer is: 3450.", "3450"), True)
check("gsm8k latex text", judge(G, "$$\n\\text{Answer: } 3450\n$$", "3450"), True)
check("gsm8k sentence bold", judge(G, "### Final Answer:\nDarla pays a total of **$3450**.", "3450"), True)
check("gsm8k sentence plain", judge(G, "### Final Answer:\nJohn has a total of 3450 animals.", "3450"), True)
check("gsm8k sentence+check", judge(G, "### Final Answer:\nJohn has a total of 3450 animals.\n\nCheck: 3450 = 3000 + 450.", "3450"), True)
check("gsm8k parens", judge(G, "Answer: (3450)", "3450"), True)
check("gsm8k approximately", judge(G, "Answer: approximately 3450", "3450"), True)
# 反方向：截断的思考，中途的数撞上 gold —— 必须判错（审计 §3.2 最后一条）
check("gsm8k truncated FP", judge(G, "Let me compute. So the answer is 3450. But wait, maybe I should", "3450"), False)
# 比较层直接收到带前缀的串（旧抽取器产物 / RL rollout 重判）也要能取数
check("gsm8k clean prefixed", G("Answer: 3450", "3450"), True)
check("gsm8k clean is-prefix", G("is: 3450.", "3450"), True)
check("gsm8k clean sentence", G("Darla pays a total of $3450.", "3450"), True)
check("gsm8k wrong stays wrong", G("Answer: 3451", "3450"), False)
check("gsm8k multi-number sentence", G("I got 3450 then 3451 and 3452", "3450"), False)

# ---------------------------------------------------------------------------
# §4.2 MATH：等价形式（应判对）
# ---------------------------------------------------------------------------
M = evaluate_math
check("math degree 30", M("30", "30^\\circ"), True)
check("math degree 90", M("90^\\circ", "90"), True)
check("math degree 76", M("76", "76^\\circ"), True)
check("math interval", M("[-2,7]", "x \\in [-2,7]"), True)
check("math choice letter", M("C", "\\text{(C)}"), True)
check("math choice bold", M("\\textbf{(B)}", "(B)"), True)
check("math thin-space commas", M("11111111100", "11,\\!111,\\!111,\\!100"), True)
check("math brace comma", M("1000", "1{,}000"), True)
check("math pred comma", M("1,000", "1000"), True)
check("math cdot", M("2000", "2\\cdot10^{3}"), True)
check("math times", M("12", "3\\times 4"), True)
check("math mixed number", M("\\frac{5}{2}", "2\\frac{1}{2}"), True)
check("math eq prefix", M("2", "x=2"), True)
check("math percent", M("50", "50\\%"), True)    # 审计 §4.2：剥百分号后 50 = 50
check("math percent frac", M("75\\%", "\\frac{3}{4}"), True)  # 75% = 0.75 = 3/4
check("math percent value", M("75\\%", "0.75"), True)
check("math unit", M("5", "5\\text{ cm}"), True)
check("math tuple eq", M("(0, 0)", "(a, b) = (0, 0)"), True)
check("math equation rhs", M("121 + 909 = 1030", "1030"), True)
check("math boxed equation", judge(M, "So \\boxed{121 + 909 = 1030}", "1030"), True)
# 过松的两条（应判错）
check("math mixed number FP", M("1", "2\\frac{1}{2}"), False)
check("math approx FP", M("3.142857", "\\frac{22}{7}"), False)
# 真错的不许过
check("math sqrt wrong", M("4\\sqrt{29}", "2\\sqrt{113}"), False)
check("math simple wrong", M("7", "8"), False)
# 既有行为不回归
check("math frac", M("\\frac{1}{2}", "0.5"), True)
check("math sqrt", M("\\sqrt{2}", "2^{0.5}"), True)
check("math boxed extract", judge(M, "reasoning \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"), True)
check("math time", M("05:00", "5:00"), True)

# ---------------------------------------------------------------------------
# §5.2 AIME：占位行 / 算式 / 截断
# ---------------------------------------------------------------------------
A = evaluate_aime
# 占位符回显：正文有 $120$，末尾 "### <integer>" 下一行才是答案
check("aime placeholder", judge(A, "We find $120$ possibilities.\n### <integer>\n49", "49"), True)
check("aime placeholder gepa gold", judge(A, "### <integer>\n49", "### 49"), True)
check("aime final answer placeholder", judge(A, "### <final answer>\n49", "49"), True)
check("aime answer placeholder", judge(A, "### <answer>\n49", "49"), True)
# 算式终答
check("aime equation", judge(A, "### 1 + 11 + 37 = 49", "49"), True)
check("aime equation clean", A("1 + 11 + 37 = 49", "49"), True)
# 截断假阳性：思考里撞上 gold，没有终答 —— 必须判错
check("aime truncated 60", judge(A, "The triangle has 60-degree angles, so each angle is 60", "60"), False)
check("aime truncated 82", judge(A, "Maybe the answer is 82? But I need to check", "82"), False)
check("aime clean truncated", A("60-degree angles everywhere, 60 again", "60"), False)
# 正常写法
check("aime answer line", judge(A, "Answer: 49", "49"), True)
check("aime is prefix", A("is: 49.", "49"), True)
check("aime hashes", judge(A, "### 49", "49"), True)
check("aime boxed", judge(A, "\\boxed{49}", "49"), True)
check("aime bold", judge(A, "**49**", "49"), True)
check("aime comma gold", A("468", "### 468"), True)
check("aime wrong", judge(A, "Answer: 50", "49"), False)
check("aime truncated wrong num", judge(A, "Answer: 49. But wait, let me recheck", "49"), False)

# ---------------------------------------------------------------------------
# §6 HotpotQA：双口径 + 抽取错配
# ---------------------------------------------------------------------------
H = evaluate_hotpotqa
check("hotpot em equal", H("Dallas", "Dallas"), True)
check("hotpot em normalize", H("the Dallas.", "Dallas"), True)
check("hotpot em specific FN", H("Film director", "director"), False)
check("hotpot em vague FN", H("England", "North West England"), False)
check("hotpot containment specific", hotpotqa_containment_match("Film director", "director"), True)
check("hotpot containment vague", hotpotqa_containment_match("England", "North West England"), True)
check("hotpot containment wrong", hotpotqa_containment_match("Chicago", "Dallas"), False)
check("hotpot em is primary", evaluate_hotpotqa is hotpotqa_em, True)
# §6.4 抽取错配：标题行 + Answer: 行，严格 EM 下也要判对
check("hotpot heading+answer", judge(H, "Thus, the answer is:\n\nAnswer: Dallas", "Dallas"), True)
# 过度捕获不再把 gold 当子串撞对（EM 口径）
check("hotpot overcapture", judge(H, 'Answer: "The Dead Zone" because it\'s the only other film, unlike The Outsiders', "The Outsiders"), False)
check("hotpot plain answer", judge(H, "Answer: University of Southern California", "University of Southern California"), True)

# ---------------------------------------------------------------------------
# 抽取层新规则的直接断言
# ---------------------------------------------------------------------------
check("extract heading next line", extract("### Final Answer:\nAnswer: 3450"), "3450")
check("extract no cross-line", extract("Final answer:\n\nAnswer: 3450"), "3450")
check("extract is inline", extract("The final answer is: 3450."), "3450")
check("extract placeholder integer", extract("body $120$\n### <integer>\n49"), "49")
check("extract boxed wins last", extract("\\boxed{1} then \\boxed{2}"), "2")
check("extract hashes", extract("work\n#### 3450"), "3450")
check("extract answer tag", extract("<answer>49</answer>"), "49")
check("extract standalone last line", extract("some reasoning without markers\n3450"), "3450")
check("extract truncated returns raw", extract("the answer is 3450. But wait, maybe I should"), "the answer is 3450. But wait, maybe I should")
check("extract last-marker-wins", extract("Answer: 1\nmore work\nAnswer: 2"), "2")
check("extract heading sentence", extract("### Final Answer:\nJohn has a total of 3450 animals."), "John has a total of 3450 animals.")

# ---------------------------------------------------------------------------
if FAILS:
    print(f"grading regression: {len(FAILS)} FAILED")
    for f in FAILS:
        print("  " + f)
    sys.exit(1)
print("grading regression: OK (audit §3.2/§4.2/§5.2/§6.4 constructed samples)")
