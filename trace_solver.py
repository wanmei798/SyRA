from __future__ import annotations

import json
import re
from typing import List, Optional, TYPE_CHECKING, Tuple

from backbone import deepseek_inference
from prompts import get_prompt

if TYPE_CHECKING:
    from trace_types import TraceTree


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[.?!]+$", "", s)
    return s


def gather_context(*,
                   root_question: str,
                   current_generators: List[str],
                   parent_node_id: Optional[str],
                   tree: Optional["TraceTree"]) -> str:
    parts: List[str] = []

    rq = (root_question or "").strip()
    if rq:
        parts.append("Root Question:\n" + rq)

    gens = [g for g in (current_generators or []) if (g or "").strip()]
    if gens:
        parts.append("Important Sentences (current level):\n- " + "\n- ".join(gens))

    if tree is not None and parent_node_id:
        facts_chain: List[str] = []
        cur = parent_node_id
        seen = set()
        while cur in (tree.nodes or {}) and cur is not None:
            n = tree.nodes[cur]
            for f in n.facts or []:
                key = _norm(f)
                if key and key not in seen:
                    seen.add(key)
                    facts_chain.append(f)
            cur = n.parent_id
        facts_chain.reverse()
        if facts_chain:
            parts.append("Known Facts (from path):\n- " + "\n- ".join(facts_chain))

    return "\n\n".join(parts).strip()


def solve_answer(question: str, context: str = "") -> str:
    q = (question or "").strip()
    if not q:
        return ""
    try:
        context_part = ""
        if context:
            context_part = "Context:\n" + context + "\n\n"

        prompt = (
            "You are a precise math word-problem solver.\n"
            "Use ONLY the given context; reuse numbers from it when applicable.\n"
            "If the context already determines the value, compute it. "
            "If information is truly missing, say 'Insufficient information'.\n"
            "Return ONLY the final numeric/text answer, without any units or symbols.\n\n"
            f"{context_part}"
            f"Q: {q}\nA:"
        )
        ans = deepseek_inference(prompt).strip()
        ans = re.sub(r"^(final\s+)?answer\s*:\s*", "", ans, flags=re.I).strip()
        return ans if ans else "[No answer]"
    except Exception as e:
        return f"[Answer unavailable: {e}]"


def solve_with_rationale(question: str, context: str = "") -> Tuple[str, List[str]]:
    """
    Returns (final_answer, steps_list)
    steps_list: FULL step-by-step reasoning (initial reasoning for root)
    """
    q = (question or "").strip()
    if not q:
        return "", []
    try:
        prompt = get_prompt("Solve_Full_JSON", question=q, context=context or "")
        raw = (deepseek_inference(prompt, temperature=0.2, max_tokens=768) or "").strip()
        m = re.search(r"\{.*\}", raw, flags=re.S)
        jtxt = m.group(0) if m else raw
        obj = json.loads(jtxt)
        steps = obj.get("steps", [])
        answer = str(obj.get("answer", "")).strip()
        cleaned = []
        for s in steps if isinstance(steps, list) else []:
            s = (str(s) or "").strip()
            if s:
                cleaned.append(s)
        if answer:
            return answer, cleaned
    except Exception:
        pass
    ans = solve_answer(q, context=context)
    return ans, []
