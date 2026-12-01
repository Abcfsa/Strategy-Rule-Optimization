"""答案判分函数（按数据集）。

从 openai_api_test 移植的纯字符串/数值处理函数，使 SRO 自包含，
不触发 openai_api_test 顶层对 openai 库的 import。

- math    : extract_boxed + LaTeX 归一化 + AST 数值求值
- gsm8k   : 终答行内取数（整数/小数/分数），见 _answer_line_number
- aime    : 0-999 整数，同一取数函数；取不到数即判错（不再取串里第一个整数）
- hotpotqa: 官方严格 EM（规范化相等）；包含匹配另存 hotpotqa_containment_match
            供 summary 双口径记录（26.12.1 判分审计 §6：两种口径不能混用）

判分修复依据：26.12.1-reps/report_grading_audit.md（GSM8K 前缀假阴性、
AIME 截断假阳性、MATH 等价形式漏判）。构造样例回归测试在 tests/test_grading.py。
- ifbench / livebench: 可验证指令跟随（移植自 IFBench 官方 strict 判分，
                       对完整回答逐约束 check_following，全过才算对）
- pupa    : 隐私脱敏（PII 单元泄漏检查 + 输出有效性）

IF/PUPA 的 gold 不是单个答案串，而是结构化约束（约束列表 / PII 单元），
统一编码为 JSON 字符串放进 TrainSample.answer，judger 内部解析——这样不改
TrainSample / engine 的两参数 judger 接口 (prediction, gold)。
"""

from __future__ import annotations

import ast
import json
import math as _math
import operator
import re
import string as _string


# ---------------------------------------------------------------------------
# 通用：boxed 提取
# ---------------------------------------------------------------------------


def extract_boxed(text: str) -> str:
    """从文本中提取 \\boxed{...} 的内容，正确处理嵌套花括号。

    使用最后一个 \\boxed（通常是最终答案）。
    """
    idx = text.rfind("\\boxed")
    if idx == -1:
        return ""
    start = text.find("{", idx)
    if start == -1:
        return ""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i].strip()
    return text[start + 1:].strip()


# ---------------------------------------------------------------------------
# MATH
# ---------------------------------------------------------------------------


# 判分器版本：写进 summary.json 的 grading 块，运行产物能对上判决口径
GRADING_VERSION = "2026-12-01-audit-fix"


def _math_normalize_answer(answer: str) -> str:
    """标准化 MATH 答案以便比较（保留结构，仅统一格式）。

    26.12.1 审计 §4 补充的归一化（两侧同样处理，等价形式才认得出）：
      - `^\\circ` / `°`（度数）、`\\%` / `%`（百分号）删除；
      - `,\\!`、`{,}` 及数字间千分位逗号删除；
      - `x =`、`x \\in` 这类"变量 = / ∈"前缀剥掉；
      - `(a, b) = (0, 0)` 这类坐标等式取右值。
    `\\text{...}` 展开后残留的单位词（cm、hours 等）在求值层剥（见
    _simplify_latex_for_eval），不在这里删——`\\text{(C)}` 展开成 (C)
    还要靠它和选项字母 C 比。
    """
    a = answer.strip().strip('$')
    a = re.sub(r'\\[,;:! ]', '', a)
    a = re.sub(r'\\(left|right)', '', a)
    a = re.sub(r'\\[dt]frac', r'\\frac', a)
    a = re.sub(r'\\text\{([^{}]*)\}', r'\1', a)
    a = re.sub(r'\\(?:mathrm|operatorname|textbf|textit|mathbf)\{([^{}]*)\}', r'\1', a)
    # 千分位：,\!（LaTeX 细空格逗号）与 {,}，以及数字间的裸逗号
    a = a.replace(',\\!', '').replace('{,}', '')
    a = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', a)
    # 千分位裸逗号只动纯数字串："[-2,7]" 是区间不能拆，"1,000" 是千分位
    if re.fullmatch(r'-?\d[\d,]*(?:\.\d+)?', a.strip()):
        a = a.replace(',', '')
    # 度数删除；百分号这里只剥掉（字符串比较用），数值换算在
    # _try_numeric_eval 里做（"75\%" = 0.75，审计 §4.2）
    a = re.sub(r'\^\s*(?:\\circ|\{\\circ\}|o\b)', '', a)
    a = a.replace('°', '').replace('\\%', '').rstrip('%')
    # "x =" / "x \in" / "(a, b) =" 前缀（左侧是短变量或坐标组才剥，
    # 不动 "1 + 1 = 2" 这类等式——那由 _answer_line_number / 求值层处理）
    a = re.sub(r'^\s*(?:\([a-z](?:\s*,\s*[a-z])*\)|[a-z](?:_\{?\w+\}?)?)\s*(?:=|\\in)\s*', '', a)
    a = re.sub(r'\s+', ' ', a)
    return a.lower().strip()


# 常见单位词（\text{ cm} 展开后残留；只剥"数字后紧跟的单位"，不动变量）
_UNIT_WORDS = (
    'cm', 'mm', 'km', 'm', 'ft', 'in', 'inches', 'inch', 'feet', 'foot',
    'miles', 'mile', 'meters', 'meter', 'seconds', 'second', 'sec', 's',
    'minutes', 'minute', 'min', 'hours', 'hour', 'hr', 'h', 'days', 'day',
    'degrees', 'degree', 'units', 'unit', 'square', 'cubic', 'dollars',
    'dollar', 'cents', 'cent', 'ways', 'people', 'students', 'apples',
)
_UNIT_RE = re.compile(r'(?<=\d)(?:' + '|'.join(_UNIT_WORDS) + r')\b')


def _simplify_latex_for_eval(s: str) -> str:
    """把常见 LaTeX 答案形式转成可计算的纯文本。

    26.12.1 审计 §4 的修复：
      - `\\cdot`、`\\times` 换成乘号而不是随命令一起删掉
        （"2\\cdot10^{3}" 曾被删成 "210**3"）；
      - 带分数 `2\\frac{1}{2}` 按 2+1/2 求值（曾按 2*1/2 求成 1，
        gold 2½ 时预测答 1 也判对）；
      - 数字后紧跟的单位词剥掉（"5 cm" → 5）。
    """
    s = _math_normalize_answer(s)
    s = s.replace(' ', '')
    s = s.replace('\\cdot', '*').replace('\\times', '*')
    # 带分数：整数紧跟 \frac{a}{b} → (整数+a/b)。须在 frac 展开之前做。
    s = re.sub(r'(\d+)\\frac\{([^{}]+)\}\{([^{}]+)\}', r'(\1+(\2)/(\3))', s)
    frac_pat = r'\\frac\{([^{}]+)\}\{([^{}]+)\}'
    sqrt_pat = r'\\sqrt\{([^{}]+)\}'
    for _ in range(10):
        new_s = re.sub(sqrt_pat, r'sqrt(\1)', s)
        new_s = re.sub(frac_pat, r'(\1)/(\2)', new_s)
        if new_s == s:
            break
        s = new_s
    s = re.sub(r'\\sqrt\[([^\]]*)\]\{([^{}]+)\}', r'(\2)**(1/(\1))', s)
    s = s.replace('\\pi', 'pi')
    s = s.replace('{', '').replace('}', '')
    s = re.sub(r'\\[a-zA-Z]+', '', s)
    s = _UNIT_RE.sub('', s)
    s = re.sub(r'(\d)([a-z(])', r'\1*\2', s)
    s = s.replace('^', '**')
    s = re.sub(r'(?<![\d.])0+(?=\d)', '', s)
    return s.strip()


def _try_numeric_eval(s: str):
    """尝试把答案求值为数字。失败返回 None。

    安全性：使用 ast 白名单求值，只允许数字常量、算术运算符、
    sqrt() 调用和 pi/e 常量，不执行任意代码。
    """
    s = _simplify_latex_for_eval(s)
    if not s:
        return None
    _BIN_OPS = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod,
    }
    _UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}

    def _eval_node(node):
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == 'sqrt' and len(node.args) == 1 and not node.keywords:
            return _math.sqrt(_eval_node(node.args[0]))
        if isinstance(node, ast.Name) and node.id in ('pi', 'e'):
            return _math.pi if node.id == 'pi' else _math.e
        raise ValueError("disallowed node")

    try:
        tree = ast.parse(s, mode='eval')
        return float(_eval_node(tree))
    except Exception:
        return None


def evaluate_math(prediction: str, ground_truth: str) -> bool:
    """MATH 答案比较（支持 LaTeX 等价形式）。"""
    if "\\boxed" in prediction:
        boxed = extract_boxed(prediction)
        if boxed:
            prediction = boxed
    if "\\boxed" in ground_truth:
        boxed = extract_boxed(ground_truth)
        if boxed:
            ground_truth = boxed

    pred_norm = _math_normalize_answer(prediction)
    gt_norm = _math_normalize_answer(ground_truth)

    if pred_norm == gt_norm:
        return True

    def _tight(s):
        return re.sub(r'\s+', '', s).replace('{', '').replace('}', '')
    if _tight(pred_norm) == _tight(gt_norm):
        return True

    # 时刻 HH:MM（审计 §4.3 MATH run 的 "05:00" 对 "5:00"）：
    # 时、分各自数值相等即同一时刻
    tp = re.fullmatch(r'(\d{1,2}):(\d{2})', pred_norm)
    tg = re.fullmatch(r'(\d{1,2}):(\d{2})', gt_norm)
    if tp and tg and int(tp.group(1)) == int(tg.group(1)) \
            and int(tp.group(2)) == int(tg.group(2)):
        return True

    # 选项字母：至少一侧带括号 "(C)"（\text{(C)} 展开后的形态）才认选项，
    # 另一侧可以是裸字母 C。两个裸字母不走这里——"e" 是自然常数，
    # 不能当选项 E；真相等的话前面的字符串比较已经判对。
    paren_p = re.fullmatch(r'\(([a-e])\)', pred_norm)
    paren_g = re.fullmatch(r'\(([a-e])\)', gt_norm)
    bare_p = re.fullmatch(r'([a-e])', pred_norm)
    bare_g = re.fullmatch(r'([a-e])', gt_norm)
    if paren_p and (paren_g or bare_g):
        other = (paren_g or bare_g).group(1)
        if other == paren_p.group(1):
            return True
    if paren_g and bare_p and paren_g.group(1) == bare_p.group(1):
        return True

    pn = _try_numeric_eval(prediction)
    gn = _try_numeric_eval(ground_truth)
    if pn is not None and gn is not None:
        # 相对容差 1e-9（审计 §4.2）：旧版绝对 1e-6 让 22/7 的 6 位小数
        # 近似 3.142857（差 1.4e-7）混过去；1e-9 相对容差拦下它，
        # 同时放过 sqrt/分数求值的浮点噪声（~1e-15 量级）。
        if abs(pn - gn) <= 1e-9 * max(abs(pn), abs(gn), 1.0):
            return True
        # 预测带百分号：按语义换算再比（"75\%" = 0.75 = 3/4）。
        # gold 侧不换算——"50" 对 "50\%" 按审计表判对（gold 是裸数）。
        if re.search(r'\d\s*\\?%', prediction):
            pn_pct = _try_numeric_eval(re.sub(r'(\d+(?:\.\d+)?)\s*\\?%', r'(\1/100)', prediction))
            if pn_pct is not None and abs(pn_pct - gn) <= 1e-9 * max(abs(pn_pct), abs(gn), 1.0):
                return True
        return False

    # 终答写成算式（"121 + 909 = 1030"，审计 §4.4）：取等式右值再比一次。
    # 只认两侧都能求值的情形，不做递归展开。
    for cand, other in ((prediction, ground_truth), (ground_truth, prediction)):
        if '=' in cand:
            rhs = cand.rsplit('=', 1)[1].strip()
            rn, on = _try_numeric_eval(rhs), _try_numeric_eval(other)
            if rn is not None and on is not None and abs(rn - on) < 1e-6:
                return True
    return False


# ---------------------------------------------------------------------------
# 终答行内取数（GSM8K / AIME 共用；26.12.1 审计 §3、§5）
# ---------------------------------------------------------------------------

# 数字 token：千分位整数 / 小数 / 分数（a/b）。
_NUM_TOKEN = r'-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?'
# 边界：前面不能是字母/数字/下划线（"v2" 的 2 不取）；后面不能紧跟
# 字母数字或"逗号+数字"（千分位中途）。"3.14" 的小数点由 token 吃掉；
# "3450." 句号收尾可取。句号后面还续着句子的（截断思考）由
# _answer_line_number 的词数上限和抽取层的截断守卫拦，不在这里猜。
_NUM_RE = re.compile(r'(?<!\w)(' + _NUM_TOKEN + r')(?!\w|,\d)')


def _strip_answer_decorations(s: str) -> str:
    """剥掉终答串外面常见的包装，不动句子内部。

    $、\\boxed{}、[]、引号、markdown 加粗/引用、`(3450)` 的圆括号、
    `approximately / about / around / roughly` 前缀、结尾句号。
    """
    s = s.strip().strip('$').strip()
    boxed = re.search(r'\\boxed\{([^{}]*)\}', s)
    if boxed:
        s = boxed.group(1).strip()
    s = s.strip("[]'\"").strip()
    s = s.replace('**', '').lstrip('># \t').strip()
    s = re.sub(r'^(?:approximately|approx\.?|about|around|roughly)\s+', '', s,
               flags=re.IGNORECASE)
    s = s.strip()
    if re.fullmatch(r'\([^()]*\)', s):        # "(3450)"
        s = s[1:-1].strip()
    s = re.sub(r'[.。]\s*$', '', s).strip()   # 结尾句号（不动小数点）
    s = s.rstrip('%').strip()
    return s


def _answer_line_number(s: str) -> str | None:
    """从终答串里取出答案数字；取不到返回 None（调用方判错）。

    按可信度依次尝试（审计 §8"比较层在终答行内取数"）：
      1. 整串就是一个数（剥包装后）；
      2. 等式右值（"### 1 + 11 + 37 = 49" 取 49）；
      3. 串首数字（"3450 dollars"）；
      4. 短句（≤12 个词）里恰好一个数字（"Darla pays a total of $3450."）。
    多个数字的长句不取——那多半是截断的思考，不是终答。
    """
    s = _strip_answer_decorations(s)
    if not s:
        return None
    # 截断守卫（对所有路径生效）：数字后句号/问号还续着句子
    # （"49. But wait, let me recheck" / "82? But I need to check"）
    # → 被截断的思考，不是终答（审计 §3.2/§5.2）。
    if re.search(r'\d[.。?？]\s+\S', s):
        return None
    # 数字后紧跟"连字符+词"（"60-degree angles"）的是单位/编号描述，
    # 不是答案数。负数（"-5"）不受影响：连字符在数字前。
    if re.search(r'\d-[A-Za-z]', s):
        return None
    if re.fullmatch(_NUM_TOKEN, s):
        return s.replace(' ', '')
    if '=' in s:
        rhs = _strip_answer_decorations(s.rsplit('=', 1)[1])
        if re.fullmatch(_NUM_TOKEN, rhs):
            return rhs.replace(' ', '')
    m = re.match(r'(' + _NUM_TOKEN + r')(?!\w|,\d)', s)
    if m:
        return m.group(1).replace(' ', '')
    if len(s.split()) <= 12:
        nums = _NUM_RE.findall(s)
        if len(nums) == 1:
            return nums[0].replace(' ', '')
    return None


# ---------------------------------------------------------------------------
# GSM8K
# ---------------------------------------------------------------------------


def _clean_gsm8k_answer(s: str) -> str:
    """清理 GSM8K 答案：终答行内取数（见 _answer_line_number）。

    取不到数时返回剥包装后的原串（保持字符串相等的路径，如空 gold）。
    """
    num = _answer_line_number(s)
    if num is not None:
        return num
    return _strip_answer_decorations(s)


def evaluate_gsm8k(prediction: str, ground_truth: str) -> bool:
    """GSM8K 答案比较（支持整数、小数、分数）。"""
    pred = _clean_gsm8k_answer(prediction)
    gt = _clean_gsm8k_answer(ground_truth)
    if pred == gt:
        return True

    def to_num(s):
        s = s.strip()
        if '/' in s:
            parts = s.split('/')
            if len(parts) == 2:
                try:
                    return float(parts[0]) / float(parts[1])
                except (ValueError, ZeroDivisionError):
                    pass
        try:
            return float(s.replace(',', ''))
        except (ValueError, TypeError):
            return None

    pn, gn = to_num(pred), to_num(gt)
    if pn is not None and gn is not None:
        return abs(pn - gn) < 1e-6
    return False


# ---------------------------------------------------------------------------
# AIME
# ---------------------------------------------------------------------------


def _clean_aime_answer(s: str) -> str:
    """清理 AIME 答案：终答行内取数（_answer_line_number），返回纯数字串。

    26.12.1 审计 §5：不再 re.search 取串里第一个整数——那会把截断的
    思考（"60-degree angles…82? But I need to check"）里撞上的数判对。
    `Answer: 49`、`### 1+11+37 = 49`、`**49**` 这类写法由取数函数接住；
    取不到数返回剥包装后的原串（int() 失败 → 判错）。
    """
    s = re.sub(r'^#{1,4}\s*', '', s.strip())   # GEPA 的 "### 468" 前缀
    num = _answer_line_number(s)
    if num is not None:
        return num.replace(',', '')
    return _strip_answer_decorations(s).replace(',', '')


def evaluate_aime(prediction: str, ground_truth: str) -> bool:
    """判断 AIME 答案是否正确（0-999 整数）。

    gold 侧（loader 给的 "### 49" 或裸 "49"）用宽松清理——它是可信的
    终答，不需要截断守卫；预测侧走 _clean_aime_answer 的严格取数。
    """
    pred_str = _clean_aime_answer(prediction)
    gt_clean = re.sub(r'^#{1,4}\s*', '', ground_truth.strip())
    gt_num = _answer_line_number(gt_clean)
    gt_str = (gt_num if gt_num is not None
              else _strip_answer_decorations(gt_clean)).replace(',', '')
    if pred_str == gt_str:
        return True
    try:
        return int(pred_str) == int(gt_str)
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# HotpotQA
# ---------------------------------------------------------------------------


def _normalize_text(s: str) -> str:
    """SQuAD 风格文本规范化：小写、去标点、去冠词、压缩空格。"""
    s = s.lower().strip().strip("[]'\"")
    s = s.translate(str.maketrans('', '', _string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def hotpotqa_em(prediction: str, ground_truth: str) -> bool:
    """HotpotQA 官方严格 EM：规范化后相等（对齐官方 exact_match_score）。

    26.12.1 审计 §6 定的主判决口径：驱动 correct 字段、反思与 GEPA 分数。
    """
    pred_clean = _normalize_text(prediction)
    gt_clean = _normalize_text(ground_truth)
    if not gt_clean:
        return not pred_clean
    return pred_clean == gt_clean


def hotpotqa_containment_match(prediction: str, ground_truth: str) -> bool:
    """包含匹配（旧口径）：规范化相等，或 gold 与预测互相词边界包含。

    只用于 summary 的双口径记录（hotpotqa_match_modes 块），不进 correct。
    与官方 EM 的差：预测更笼统（"England" 对 "North West England"）或
    更具体（"Film director" 对 "director"）都算对，绝对值偏高 2–8pp。
    """
    if hotpotqa_em(prediction, ground_truth):
        return True
    pred_clean = _normalize_text(prediction)
    gt_clean = _normalize_text(ground_truth)
    if not pred_clean or not gt_clean:
        return False
    if re.search(r'\b' + re.escape(gt_clean) + r'\b', pred_clean):
        return True
    if re.search(r'\b' + re.escape(pred_clean) + r'\b', gt_clean):
        return True
    return False


# 主判决 = 官方严格 EM（用户 2026-12-01 定）
evaluate_hotpotqa = hotpotqa_em


# ---------------------------------------------------------------------------
# 可验证指令跟随：IFBench / LiveBench
# ---------------------------------------------------------------------------
#
# gold 是 JSON 字符串：{"prompt": str, "instruction_id_list": [str],
#                       "kwargs": [{...}]}
# prediction 是模型的【完整回答】（answer_type=verifiable 时 engine 不做答案抽取，
# 直接把 raw 交给本 judger）。判分复刻 IFBench 官方 evaluation_lib 的 strict 逻辑：
# 逐约束构造 Instruction、build_description(**kwargs)，全部 check_following 通过才算对。
#
# IFBench 官方 registry 同时覆盖 25 个经典 IFEval 约束与 58 个 OOD 约束，
# 故 ifbench 与 livebench 共用同一套 verifier 与本函数。

_IF_REGISTRY = None          # 懒加载缓存：首次调用才 import 重依赖包
_IF_IMPORT_ERROR = None      # 记录首次导入失败原因，供清晰报错


class VerifierEnvironmentError(ImportError):
    """IF verifier 环境问题（缺依赖 / 缺 nltk 语料）。

    继承 ImportError：_parse_output 对 ImportError 显式放行（不吞成 False），
    保证"环境没装好"不会被误读成"模型全错"。
    """


def _load_if_registry():
    """懒加载 IFBench verifier registry（首次调用触发 nltk/emoji 等重依赖导入）。

    缺依赖时抛出带安装指引的 VerifierEnvironmentError，而非静默判 False——
    避免"环境没装依赖"被误读成"模型全错"。导入成功后校验 nltk 语料齐备
    （上游 download_nltk_resources 在离线时静默失败，语料缺失要到 check_following
    才炸 LookupError），缓存后后续调用零开销。
    """
    global _IF_REGISTRY, _IF_IMPORT_ERROR
    if _IF_REGISTRY is not None:
        return _IF_REGISTRY
    if _IF_IMPORT_ERROR is not None:
        raise VerifierEnvironmentError(_IF_IMPORT_ERROR)
    try:
        from .ifbench_verifier import instructions_registry
        registry = instructions_registry.INSTRUCTION_DICT
        # 校验 nltk 语料：缺任何一项都会在 check_following 内部炸 LookupError，
        # 提前在这里显式报错（附离线预取指引）
        import nltk
        missing = []
        for res in ("tokenizers/punkt", "tokenizers/punkt_tab",
                    "corpora/stopwords", "taggers/averaged_perceptron_tagger_eng"):
            try:
                nltk.data.find(res)
            except LookupError:
                missing.append(res)
        if missing:
            raise LookupError(
                f"nltk resources missing: {missing}. Pre-fetch on a networked "
                f"host: python -c \"import nltk; [nltk.download(p) for p in "
                f"('punkt','punkt_tab','stopwords','averaged_perceptron_tagger_eng')]\""
            )
        _IF_REGISTRY = registry
        return _IF_REGISTRY
    except (ImportError, LookupError) as e:
        name = getattr(e, "name", None) or str(e)
        _IF_IMPORT_ERROR = (
            f"IFBench/LiveBench verifier environment problem ({name}). "
            f"Install deps with: pip install -r requirements-if.txt"
        )
        raise VerifierEnvironmentError(_IF_IMPORT_ERROR) from e


def _evaluate_if_style(prediction: str, gold: str) -> bool:
    """IFBench / LiveBench 共用的 strict 约束判分。

    对完整回答 prediction 逐条验证 gold(JSON) 里的约束；全部通过返回 True。
    gold 解析失败视为该样本判分错误（False），不抛异常中断评测。

    官方 strict 语义：空回答直接 False；check_following 收到【未 strip】的
    完整回答（部分约束如 no_whitespace / end_checker 对首尾空白敏感）。
    环境问题（VerifierEnvironmentError / nltk LookupError）显式上抛，
    不落入调用方的兜底 False。
    """
    registry = _load_if_registry()
    try:
        spec = json.loads(gold)
        instruction_id_list = spec["instruction_id_list"]
        kwargs_list = spec["kwargs"]
        prompt = spec.get("prompt", "")
    except (ValueError, KeyError, TypeError):
        return False

    if not prediction or not prediction.strip():
        return False
    if len(instruction_id_list) != len(kwargs_list):
        # gold 编码错位：数据问题，显式报错而非静默 False
        raise VerifierEnvironmentError(
            f"IF gold mismatch: {len(instruction_id_list)} ids vs "
            f"{len(kwargs_list)} kwargs"
        )

    for index, instruction_id in enumerate(instruction_id_list):
        instruction_cls = registry.get(instruction_id)
        if instruction_cls is None:
            # 未知约束 id：无法验证，保守判该条不通过（与官方 KeyError 行为一致但更稳）
            return False
        instruction = instruction_cls(instruction_id)
        # 复刻官方：剔除 None 值后再 build_description
        kwargs = {k: v for k, v in kwargs_list[index].items() if v is not None}
        try:
            instruction.build_description(**kwargs)
            args = instruction.get_instruction_args()
            if args and "prompt" in args:
                instruction.build_description(prompt=prompt)
            followed = bool(instruction.check_following(prediction))
        except VerifierEnvironmentError:
            raise
        except LookupError as e:
            # nltk 语料缺失等环境问题：显式上抛，不判 False
            raise VerifierEnvironmentError(
                f"IF verifier environment problem on '{instruction_id}': {e}"
            ) from e
        if not followed:
            return False
    return True


def evaluate_ifbench(prediction: str, gold: str) -> bool:
    """IFBench 约束判分（OOD 约束为主）。见 _evaluate_if_style。"""
    return _evaluate_if_style(prediction, gold)


def evaluate_livebench(prediction: str, gold: str) -> bool:
    """LiveBench 指令跟随判分（经典 IFEval 约束）。见 _evaluate_if_style。"""
    return _evaluate_if_style(prediction, gold)


# ---------------------------------------------------------------------------
# PUPA：隐私脱敏
# ---------------------------------------------------------------------------
#
# gold 是 JSON 字符串：{"pii_units": [str], "redacted_query": str}
# prediction 是模型输出的【完整脱敏后 query】（answer_type=redaction，不抽取答案）。
# 判分以"泄漏检查"为主（对齐 PAPILLON 的 JudgeLeakage 思路，但用确定性字符串匹配、
# 不引入 LLM judge）：任一 PII 单元仍出现在输出中即判泄漏(False)；再加有效性门槛
# （非空、长度不退化、不刷 [REDACTED] 占位符——防止"全替换"策略刷分）。
#
# 注意：PUPA_TNB 的 pii_units 含 "university" 这类泛词，匹配仍可能误报泄漏；
# 默认数据集为 PUPA_New（PII 均为具体实体），此风险较低。

_REDACTED_TOKEN = re.compile(r"\[redacted\]", re.IGNORECASE)


def _pii_leaks(prediction: str, pii_units: list) -> bool:
    """任一非平凡 PII 单元出现在 prediction 中则判泄漏。

    匹配规则：
      - 纯 ASCII 单元：按首尾字符分侧加 \\b 词边界——该侧是字母/数字才加
        （避免 "yoyo" 误中 "toyota"），是标点/空白（如 <presidio_...> 占位符、
        URL、"k.f.c."）则该侧退化为子串包含（\\b 在非词字符边缘永不成立，
        会漏检）。
      - 含非 ASCII（CJK 等）单元：直接子串包含——Python 的 \\b 在 CJK 字符
        之间永不触发（CJK 全是 \\w，无边界），加边界会整体漏检中文 PII。
    平凡单元（<2 字符或无任何词字符）跳过，避免误报。
    """
    low = prediction.lower()
    for unit in pii_units:
        u = (unit or "").strip()
        # 跳过平凡单元：Unicode 感知的词字符检查（CJK 名字也算词字符，
        # 不能只看 [0-9A-Za-z]，否则中文 PII 全部漏检）
        if len(u) < 2 or not any(ch.isalnum() for ch in u):
            continue
        ul = u.lower()
        if ul.isascii():
            pre = r"\b" if ul[0].isalnum() else ""
            post = r"\b" if ul[-1].isalnum() else ""
            if re.search(pre + re.escape(ul) + post, low):
                return True
        elif ul in low:
            return True
    return False


def evaluate_pupa(prediction: str, gold: str) -> bool:
    """PUPA 脱敏判分：无 PII 泄漏 + 输出有效（不退化、不刷占位符）。

    有效性门槛（防止"把整段 query 全换成 [REDACTED]"这类退化策略刷分，
    SRO 的优化器会主动搜索能提分的策略，指标必须抗刷）：
      1. 非空；
      2. 长度不过短（gold 的 10%，且 ≥10 字符）也不过长（gold 的 3 倍，
         且 ≥50 字符）——防退化/防注水；
      3. 去掉 [REDACTED] 占位符后须保留实质内容（非占位字符 ≥15%——
         gold 自身 p1 分位为 31%，15% 只拦全替换类输出）。
    """
    try:
        spec = json.loads(gold)
        pii_units = spec.get("pii_units", [])
        gold_redacted = spec.get("redacted_query", "") or ""
    except (ValueError, KeyError, TypeError):
        return False

    pred = (prediction or "").strip()
    if not pred:
        return False
    # 长度带：过短=退化/拒答；过长=注水
    min_len = max(10, int(0.1 * len(gold_redacted)))
    max_len = max(50, 3 * len(gold_redacted))
    if not (min_len <= len(pred) <= max_len):
        return False
    # 防刷门槛：剥掉 [REDACTED] 后仍须有实质内容
    content = _REDACTED_TOKEN.sub("", pred).strip()
    if len(content) < max(10, int(0.15 * len(pred))):
        return False
    # 主判据：任一 PII 单元泄漏即失败
    if _pii_leaks(pred, pii_units):
        return False
    return True


# ---------------------------------------------------------------------------
# 分派表
# ---------------------------------------------------------------------------

JUDGERS = {
    "math": evaluate_math,
    # MATH-500：与 MATH 同一 judger（LaTeX 归一化 + 数值求值）
    "math500": evaluate_math,
    "gsm8k": evaluate_gsm8k,
    "aime": evaluate_aime,
    "hotpotqa": evaluate_hotpotqa,
    "ifbench": evaluate_ifbench,
    "livebench": evaluate_livebench,
    "pupa": evaluate_pupa,
}


def get_judger(dataset: str):
    return JUDGERS[dataset]
