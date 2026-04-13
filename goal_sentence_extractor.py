# goal_sentence_extractor.py
"""
独立脚本：从题面抽取“最后一句”（原始 & 清洗后），并拆分成 units、标注重要句。

功能流水线（按顺序）：
1) 提取题面“最后一句”（若最后一句是整句括号，则回退到倒数第二句）
2) IF 兜底拆分：If 开头优先在 ', <问句引导词>' 处分割；其次在 WH 引导词；最后退到“最后一个逗号”
   也处理 '..., if ...' 与 '问词开头 + 中间 if'
3) 句首引导短语兜底：'After/Before/... , <问句>' -> [背景, 问句]
4) 可选 T5 拆句（安全模式，优先使用 extract_important.split_complex_sentence）
5) 问句重组：修复 T5 把问句拆成“问句主干(.) + 悬空谓语(?)”的情况
6) If-枚举修复：把 '..., <问句引导词>' 前的枚举并回 If 背景
7) 问句尾部 if 清洗：把问句中 'if ...' 的条件移到背景
8) 终极去重：统一规范后保序去重
9) 重要句识别（优先使用 extract_important.predict_importance；失败则启发式）
10) 最后一条 unit 作为“清洗后的提问句”

运行示例：
  # 处理单条文本
  python goal_sentence_extractor.py --text "If milk has 3 calories per ounce how many calories did he consume?"

  # 读取 JSONL（默认 gsm8k 路径），仅前 5 条
  python goal_sentence_extractor.py --limit 5

  # 只用规则 + nltk，不用 T5
  python goal_sentence_extractor.py --text "..." --no-t5
"""

import re
import json
import argparse
from typing import List, Dict, Iterator, Optional
from nltk.tokenize import sent_tokenize

# ---------------- 可选：尝试加载 extract_important ----------------
_PRED_IMPORT = None
_SPLIT_COMPLEX = None
try:
    from extract_important import predict_importance as _PRED_IMPORT  # 返回 "Yes"/"No"
except Exception:
    _PRED_IMPORT = None

try:
    from extract_important import split_complex_sentence as _SPLIT_COMPLEX  # T5 拆句
except Exception:
    _SPLIT_COMPLEX = None

# ---------------- 路径配置 ----------------
DEFAULT_DATA_PATH = "/home/tangdz/LLM code/T5ConditionImportance/t5_classifier/gsm8k/gsm8k.jsonl"

# ---------------- 基础工具 ----------------
def _is_parenthetical_whole_sentence(s: str) -> bool:
    if not s:
        return False
    t = s.strip()
    return (
        re.match(r'^\(.*\)$', t) or
        re.match(r'^\[.*\]$', t) or
        re.match(r'^\{.*\}$', t)
    )

def extract_goal_sentence(problem_text: str) -> str:
    """用 nltk 抽取最后一句；若最后一句为整句括号，则回退为倒数第二句。"""
    sents = [x.strip() for x in sent_tokenize(problem_text or "") if x and x.strip()]
    if not sents:
        return ""
    last = sents[-1]
    if _is_parenthetical_whole_sentence(last) and len(sents) >= 2:
        return sents[-2]
    return last

def _ensure_end_punct(s: str) -> str:
    s = s.strip()
    return s if not s or s[-1] in ".?!" else s + "."

def _capitalize_first_word(s: str) -> str:
    for i, ch in enumerate(s):
        if ch.isalpha():
            return s[:i] + ch.upper() + s[i+1:]
    return s

# ---------------- T5 拆句（安全模式封装） ----------------
def _norm_substringable(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def t5_split_units(text: str) -> List[str]:
    """
    优先复用 extract_important.split_complex_sentence；失败则回退为 [text]。
    再对每段用 nltk 分句并去重。
    """
    if not text:
        return []
    pieces = [text]
    try:
        if _SPLIT_COMPLEX is not None:
            pieces = _SPLIT_COMPLEX(text) or [text]
    except Exception:
        pieces = [text]

    units, seen = [], set()
    for seg in pieces:
        for u in sent_tokenize(seg):
            u = u.strip()
            if u and u not in seen:
                seen.add(u)
                units.append(u)
    return units if units else [text]

def t5_split_units_safe(text: str) -> List[str]:
    """
    若拆句结果疑似丢关键信息（问号/if/过度缩水/非原文子串），回退原文。
    """
    orig = text.strip()
    if not orig:
        return [orig]
    units = t5_split_units(orig)

    ratio = sum(len(u) for u in units) / max(1, len(orig))
    orig_has_q = "?" in orig
    out_has_q = any("?" in u for u in units)
    orig_has_if = re.search(r"\bif\b", orig, flags=re.I) is not None
    out_has_if = any(re.search(r"\bif\b", u, flags=re.I) for u in units)

    base = _norm_substringable(orig)
    substr_ok = True
    for u in units:
        nu = _norm_substringable(u)
        if len(nu) >= 5 and nu not in base:
            substr_ok = False
            break

    suspicious = (orig_has_q and not out_has_q) or (orig_has_if and not out_has_if) or (ratio < 0.7) or (not substr_ok)
    return [orig] if suspicious else units

# ---------------- 规则增强 ----------------
_QLEAD      = r"(how|what|which|who|where|when|why|is|are|was|were|do|does|did|will|would|should|could|can)"
_WH_QLEAD   = r"(how|what|which|who|where|when|why)"
_LEAD_START = r"(after|before|when|while|once|during|over|by|at|on|upon|following|in|with)"
_AUX_START  = r"(is|are|was|were|do|does|did|has|have|had|can|could|will|would|should|may|might|must)"

def _if_boost_split(text: str) -> Optional[List[str]]:
    """
    If 开头优先在 ', <QLEAD>' 处分割；若无，则在 WH 引导词处分；再无，回退到最后一个逗号。
    另外仍然处理 ', if' 与 '问词开头 + 中间 if' 两类。
    """
    if not text:
        return None
    s = re.sub(r"\s+", " ", text.strip())
    low = s.lower()
    if " if " not in f" {low} " and not low.startswith("if "):
        return None

    # 1) If 开头
    if low.startswith("if "):
        # 1.1 逗号后直接进入问句引导词（避免匹配到条件里的 is/are）
        comma_q_matches = list(re.finditer(rf",\s*(?:{_QLEAD})\b", s, flags=re.I))
        if comma_q_matches:
            m = comma_q_matches[-1]
            cut = m.start()
            bg  = _ensure_end_punct(s[:cut].rstrip(" ,"))
            rest = s[cut+1:].lstrip()
            if bg and rest:
                if not rest.endswith("?"):
                    rest += "?"
                return [bg, rest]

        # 1.2 在 WH 引导词前切（避免用 is/are 这类动词）
        m_wh = re.search(rf"\b{_WH_QLEAD}\b", s, flags=re.I)
        if m_wh:
            cut = m_wh.start()
            bg  = _ensure_end_punct(s[:cut].rstrip(" ,"))
            rest = s[cut:].strip()
            if bg and rest:
                if not rest.endswith("?"):
                    rest += "?"
                return [bg, rest]

        # 1.3 退到最后一个逗号
        commas = list(re.finditer(r",\s+", s))
        if commas:
            last = commas[-1]
            bg  = _ensure_end_punct(s[:last.start()].strip())
            rest = s[last.end():].strip()
            if bg and rest:
                if not rest.endswith("?"):
                    rest += "?"
                return [bg, rest]

    # 2) '..., if ...'（逗号 + if）
    m3 = re.search(r",\s*if\b", low)
    if m3:
        cut = m3.start()
        left  = s[:cut].rstrip(", ").strip()
        right = s[cut+1:].strip()
        if left and right:
            left = _ensure_end_punct(left)
            return [left, right]

    # 3) 问词开头 + 中间 if
    if re.match(rf"^\s*{_QLEAD}\b", s, flags=re.I):
        m4 = re.search(r"\bif\b", low)
        if m4:
            left  = s[:m4.start()].rstrip(" ,").strip()
            right = s[m4.end():].lstrip().rstrip(" ?.!").strip()
            if left and right and len(right.split()) >= 2:
                bg = _ensure_end_punct(_capitalize_first_word(right))
                q  = left if left.endswith("?") else left + "?"
                return [bg, q]

    return None

def apply_if_boost(units: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for u in units:
        forced = _if_boost_split(u)
        cand: List[str] = []
        if forced:
            for seg in forced:
                cand.extend([x.strip() for x in sent_tokenize(seg) if x.strip()])
        else:
            cand = [u]
        for x in cand:
            if x not in seen:
                seen.add(x)
                out.append(x)
    return out

def _lead_clause_boost_split(text: str) -> Optional[List[str]]:
    """
    句首引导短语 + 逗号 + 问句：
      'After 5 days, how many ... ?' -> ['After 5 days.', 'How many ... ?']
    """
    if not text:
        return None
    s = re.sub(r"\s+", " ", text.strip())
    low = s.lower()
    if not re.match(rf"^\s*{_LEAD_START}\b", low):
        return None
    m = re.search(rf",\s*{_QLEAD}\b", s, flags=re.I)
    if not m:
        return None
    cut = m.start()
    lead = s[:cut].rstrip(", ").strip()
    q    = s[cut+1:].strip()
    if not lead or not q:
        return None
    lead = _ensure_end_punct(_capitalize_first_word(lead))
    if not q.endswith("?"):
        q += "?"
    return [lead, q]

def apply_lead_clause_boost(units: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for u in units:
        forced = _lead_clause_boost_split(u)
        cand: List[str] = [u]
        if forced:
            cand = []
            for seg in forced:
                cand.extend([x.strip() for x in sent_tokenize(seg) if x.strip()])
        for x in cand:
            if x not in seen:
                seen.add(x)
                out.append(x)
    return out

# ---------------- 问句重组：把 “问句主干(.) + 悬空谓语(?)” 合并 ----------------
def rejoin_split_question_predicate(units: List[str]) -> List[str]:
    """
    若上一单元以 WH 词开头且以 '.' 结尾，且当前单元以助动词/系动词开头，
    则两者合并为一个完整问句。
    """
    if not units:
        return units
    out: List[str] = []
    i = 0
    while i < len(units):
        cur = units[i].strip()
        if out:
            prev = out[-1].strip()
            if re.match(rf"^\s*{_WH_QLEAD}\b", prev, flags=re.I) and prev.endswith(".") \
               and re.match(rf"^\s*{_AUX_START}\b", cur, flags=re.I):
                merged = re.sub(r"[.?!]+$", "", prev) + " " + cur
                if not merged.endswith("?"):
                    merged += "?"
                out[-1] = merged
                i += 1
                continue
        out.append(cur)
        i += 1
    return out

# ---------------- 枚举修复：把 “..., <qlead>” 前的枚举并回 If-背景 ----------------
def fix_if_enumeration_mix(units: List[str]) -> List[str]:
    """
    若前一个单元以 'If' 开头，当前单元包含 ', <qlead>' 且不以问词开头，
    在 ', <qlead>' 处切分：把左侧并回前一个背景单元，当前单元改为纯问句。
    """
    if not units:
        return units
    out: List[str] = []
    i = 0
    while i < len(units):
        u = units[i]
        if out and re.match(r"^\s*if\b", out[-1], flags=re.I):
            m = re.search(r",\s*(?=(?:%s)\b)" % _QLEAD, u, flags=re.I)
            if m and not re.match(rf"^\s*{_QLEAD}\b", u, flags=re.I):
                prefix = u[:m.start()].rstrip(" ,").strip()
                question = u[m.end():].strip()
                prev = out[-1].strip()
                prev_no_end = re.sub(r"[.?!]+$", "", prev)
                merged = _ensure_end_punct(prev_no_end + (", " + prefix if prefix else ""))
                out[-1] = merged
                if question and not question.endswith("?"):
                    question += "?"
                if question:
                    out.append(question)
                i += 1
                continue
        out.append(u)
        i += 1
    return out

# ---------------- 清洗：确保“提问单元”不再含 if ----------------
def _find_question_index(units: List[str]) -> int:
    q_idx = -1
    for i, u in enumerate(units):
        if "?" in u:
            q_idx = i
    if q_idx == -1:
        q_idx = len(units) - 1
    return max(0, q_idx)

def refine_question_if_tail(units: List[str]) -> List[str]:
    """
    若“提问单元”仍含 if，把 'if' 之后的条件移到背景。
    """
    if not units:
        return units[:]
    out = units[:]
    while True:
        qi = _find_question_index(out)
        q = out[qi].strip()
        m = re.search(r"\bif\b", q, flags=re.I)
        if not m:
            break
        left = q[:m.start()].rstrip(" ,").strip()
        right = q[m.end():].lstrip().rstrip(" ?.!").strip()
        if not left or not right:
            break
        bg = _ensure_end_punct(_capitalize_first_word(right))
        q_clean = left if left.endswith("?") else left + "?"
        out = out[:qi] + [bg] + [q_clean] + out[qi+1:]
        # 精确去重
        seen, dedup = set(), []
        for u in out:
            if u not in seen:
                seen.add(u); dedup.append(u)
        out = dedup
    return out

# ---------------- 终极去重 ----------------
def _norm_for_dedup(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[.?!]+$", "", s)
    return s

def final_dedup_units(units: List[str]) -> List[str]:
    seen = set()
    out = []
    for u in units:
        key = _norm_for_dedup(u)
        if key and key not in seen:
            seen.add(key)
            out.append(u)
    return out

# ---------------- 与 extract_important 结合：重要句识别 ----------------
_HEUR_NUM = re.compile(r"\d")
_HEUR_KEY = re.compile(r"\b(per|each|every|total|remaining|difference|average|cost|price|rate|sum|how many|how much)\b", re.I)

def mark_important_units(units: List[str]) -> List[bool]:
    """
    返回与 units 等长的布尔列表，表示每句是否“重要”。
    优先使用 extract_important.predict_importance；缺失时使用温和启发式。
    """
    flags: List[bool] = []
    if _PRED_IMPORT is not None:
        for u in units:
            try:
                flags.append(_PRED_IMPORT(u) == "Yes")
            except Exception:
                flags.append(bool(_HEUR_NUM.search(u) or _HEUR_KEY.search(u)))
        return flags
    for u in units:
        flags.append(bool(_HEUR_NUM.search(u) or _HEUR_KEY.search(u)))
    return flags

# ---------------- JSONL 读取 ----------------
def iter_jsonl(path: str, key: str = "question") -> Iterator[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            q = obj.get(key, "")
            if isinstance(q, str) and q.strip():
                yield q

# ---------------- 整体管线 ----------------
def run_pipeline(qtext: str,
                 use_t5: bool = True,
                 use_if_boost: bool = True,
                 use_lead_boost: bool = True,
                 use_q_rejoin: bool = True,
                 use_enum_fix: bool = True,
                 use_q_clean: bool = True,
                 use_dedup: bool = True,
                 use_important: bool = True) -> Dict:
    """
    返回：
    {
      "raw_last_sentence": str,           # 原始最后一句
      "goal_sentence": str,               # 与 raw_last_sentence 等价，兼容字段
      "units": List[str],                 # 拆分后的单元
      "important_flags": List[bool],      # 与 units 对齐的布尔标注
      "important_units": List[str],       # 仅重要句
      "question_unit": {"text": str, "tag": "question"}  # 清洗后的提问句（units[-1]）
    }
    """
    raw_last = extract_goal_sentence(qtext)
    goal = raw_last

    units: List[str] = [goal]
    if use_if_boost:
        units = apply_if_boost(units)
    if use_lead_boost:
        units = apply_lead_clause_boost(units)
    if use_t5:
        expanded: List[str] = []
        for u in units:
            expanded.extend(t5_split_units_safe(u))
        units = expanded
    if use_q_rejoin:
        units = rejoin_split_question_predicate(units)
    if use_enum_fix:
        units = fix_if_enumeration_mix(units)
    if use_q_clean:
        units = refine_question_if_tail(units)
    if use_dedup:
        units = final_dedup_units(units)

    important_flags: List[bool] = mark_important_units(units) if use_important else [False] * len(units)
    important_units = [u for u, f in zip(units, important_flags) if f]
    question_unit = {"text": units[-1] if units else "", "tag": "question"}

    return {
        "raw_last_sentence": raw_last,
        "goal_sentence": goal,
        "units": units,
        "important_flags": important_flags,
        "important_units": important_units,
        "question_unit": question_unit,
    }

# ---------------- CLI ----------------
def main():
    parser = argparse.ArgumentParser(
        description="Extract raw/clean question, split into units, and mark important sentences."
    )
    parser.add_argument("--text", type=str, help="Single question text to process.")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH, help="Path to a JSONL file containing questions.")
    parser.add_argument("--key", type=str, default="question", help="JSON key holding the question text (default: question).")
    parser.add_argument("--limit", type=int, default=0, help="Max rows from JSONL to process (0 = no limit).")
    parser.add_argument("--outfile", type=str, default="", help="Write results to JSONL file.")

    # 功能开关
    parser.add_argument("--no-t5", action="store_true", help="Disable T5 splitting (use only nltk + rules).")
    parser.add_argument("--no-if-boost", action="store_true", help="Disable 'if' splitting enhancement.")
    parser.add_argument("--no-lead-boost", action="store_true", help="Disable 'lead-clause' splitting enhancement.")
    parser.add_argument("--no-q-rejoin", action="store_true", help="Disable rejoining split question predicate after T5.")
    parser.add_argument("--no-enum-fix", action="store_true", help="Disable the enumeration-merge fix after T5.")
    parser.add_argument("--no-q-clean", action="store_true", help="Disable moving trailing 'if' clause from question to background.")
    parser.add_argument("--no-dedup", action="store_true", help="Disable final normalized deduplication.")
    parser.add_argument("--no-important", action="store_true", help="Disable importance tagging with extract_important.")
    args = parser.parse_args()

    use_t5 = not args.no_t5
    use_if_boost = not args.no_if_boost
    use_lead_boost = not args.no_lead_boost
    use_q_rejoin = not args.no_q_rejoin
    use_enum_fix = not args.no_enum_fix
    use_q_clean = not args.no_q_clean
    use_dedup = not args.no_dedup
    use_important = not args.no_important

    outputs: List[Dict] = []

    def _process_one(qtext: str) -> Dict:
        return run_pipeline(
            qtext,
            use_t5=use_t5,
            use_if_boost=use_if_boost,
            use_lead_boost=use_lead_boost,
            use_q_rejoin=use_q_rejoin,
            use_enum_fix=use_enum_fix,
            use_q_clean=use_q_clean,
            use_dedup=use_dedup,
            use_important=use_important,
        )

    if args.text:
        outputs.append(_process_one(args.text))
    else:
        count = 0
        for qtext in iter_jsonl(args.data, args.key):
            outputs.append(_process_one(qtext))
            count += 1
            if args.limit and count >= args.limit:
                break

    # 控制台输出
    for item in outputs:
        print("🎯 提问句（原始最后一句）:", item["raw_last_sentence"])
        print("🎯 提问句（清洗后）    :", item["question_unit"]["text"])
        print("   units（★为重要句）:")
        for i, (u, imp) in enumerate(zip(item["units"], item["important_flags"]), 1):
            star = "★" if imp else " "
            print(f"   [{i}] {star} {u}")
        print("   important_units:", item["important_units"])
        print("-" * 100)

    # 可选写入 JSONL 文件
    if args.outfile:
        with open(args.outfile, "w", encoding="utf-8") as w:
            for obj in outputs:
                w.write(json.dumps(obj, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
