# restatement_filter.py
from typing import List
import json
from prompts import get_prompt
from backbone import deepseek_inference

def _parse_keep_drop_lines(raw: str, n: int) -> List[bool]:
    txt = raw.strip()
    if txt.startswith('['):
        try:
            arr = json.loads(txt)
            out = []
            for v in arr:
                if isinstance(v, bool):
                    out.append(bool(v))
                elif isinstance(v, str):
                    out.append(v.strip().lower() == "keep")
                else:
                    out.append(True)
            while len(out) < n:
                out.append(True)
            return out[:n]
        except Exception:
            pass
    lines = [l.strip().lower() for l in txt.splitlines() if l.strip()]
    result = []
    for l in lines[:n]:
        if "keep" == l or l.startswith("keep"):
            result.append(True)
        elif "drop" == l or l.startswith("drop"):
            result.append(False)
        else:
            result.append(True)
    while len(result) < n:
        result.append(True)
    return result[:n]

def llm_filter_restatement(question: str, sub_questions: List[str]) -> List[str]:
    if not sub_questions:
        return []
    subs_str = "\n".join(f"{i+1}. {sq}" for i, sq in enumerate(sub_questions))
    prompt = get_prompt("Restatement_filter", question=question, subs_str=subs_str)
    raw = deepseek_inference(prompt)
    flags = _parse_keep_drop_lines(raw, n=len(sub_questions))
    kept = [sq for sq, keep in zip(sub_questions, flags) if keep]
    return kept
