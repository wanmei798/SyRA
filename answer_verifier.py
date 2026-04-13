"""
Unified, non-special-cased answer verifier.

Goals:
- Work for ALL problems (no category-specific heuristics).
- Require FULL step-by-step reasoning to exist and align with final answer.
- Penalize inconsistencies to trigger backtracking / multi-strategy selection when needed.

This module exposes (new API):
- score_answer_with_steps(question, answer, steps) -> (score:int, notes:list[str])
- score_answer_simple(answer, steps) -> (score:int, notes:list[str])
- AnswerVerifier.verify_node(node) -> int   # writes node.score and node.verify_notes (if attrs exist)

For backward compatibility with older code:
- score_answer(...) -> int
- refine_answer(...) -> (answer, steps)
"""

from __future__ import annotations

from typing import List, Tuple, Optional, Any
import re


def _norm(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _numbers_in(text: str) -> List[str]:
    text = str(text or "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return nums


def _join_steps(steps: Optional[List[str]]) -> str:
    if not steps:
        return ""
    return " ".join(_norm(s) for s in steps if str(s).strip())


def score_answer_with_steps(question: str,
                            answer: Any,
                            steps: Optional[List[str]]) -> Tuple[int, List[str]]:
    """
    Generic scoring without any task-specific heuristics.
    Rules (all problems):
      1) steps must exist and be a non-empty list
      2) final answer should be derivable from steps (soft check: appears or is entailed numerically)
      3) consistency: steps should not contain 'Insufficient information' while answer is concrete (or vice versa)
      4) minimal clarity: steps should have at least 2 items unless the task is trivially atomic
    """
    notes: List[str] = []
    score = 100

    ans = _norm(str(answer))
    steps_text = _join_steps(steps)

    if not steps or not isinstance(steps, list):
        notes.append("No step-by-step reasoning provided.")
        score -= 50
        return max(0, score), notes

    if len([s for s in steps if str(s).strip()]) < 2:
        notes.append("Reasoning too short; expected FULL step-by-step.")
        score -= 15

    has_insuff = "insufficient information" in steps_text.lower()
    ans_insuff = ans.lower() == "insufficient information"
    if has_insuff and not ans_insuff:
        notes.append("Steps claim 'Insufficient information' but answer is concrete.")
        score -= 40
    if (not has_insuff) and ans_insuff:
        notes.append("Answer says 'Insufficient information' but steps contain concrete computation.")
        score -= 30

    appears_verbatim = ans and ans in steps_text
    if not appears_verbatim:
        ans_nums = _numbers_in(ans)
        if ans_nums:
            missing = [n for n in ans_nums if n not in _numbers_in(steps_text)]
            if missing:
                notes.append(f"Final answer numbers {missing} not found in steps.")
                score -= 25
        else:
            notes.append("Final answer text not substantiated by steps.")
            score -= 20

    score = max(0, min(100, score))
    return score, notes


def score_answer_simple(answer: Any,
                        steps: Optional[List[str]]) -> Tuple[int, List[str]]:
    return score_answer_with_steps("", answer, steps)


class AnswerVerifier:
    """
    Minimal, project-agnostic verifier that can be used on TraceNode-like objects.
    """

    def verify_node(self, node: Any) -> int:
        steps = getattr(node, "initial_steps_detailed", None)
        if not steps:
            steps = getattr(node, "steps_detailed", None)

        question = getattr(node, "text", "")
        answer = getattr(node, "answer", "")

        score, notes = score_answer_with_steps(question, answer, steps)

        try:
            setattr(node, "score", score)
        except Exception:
            pass
        try:
            setattr(node, "verify_notes", notes)
        except Exception:
            pass
        return score


# ========= Backward-compatibility shims =========

def score_answer(*args, **kwargs) -> int:
    question = ""
    answer = ""
    steps = None

    if len(args) == 3:
        question, answer, steps = args[0], args[1], args[2]
    elif len(args) == 2:
        a0, a1 = args[0], args[1]
        if isinstance(a1, list):
            s = str(a0).strip()
            if len(s) <= 10 and any(ch.isdigit() for ch in s):
                answer = s
                steps = a1
            else:
                question = str(a0)
                steps = a1
                answer = ""
        else:
            question, answer = str(a0), str(a1)
            steps = []
    elif len(args) == 1:
        answer = str(args[0])
        steps = []
    else:
        return 0

    score, _ = score_answer_with_steps(str(question or ""), str(answer or ""), steps or [])
    return int(score)


def refine_answer(question: str,
                  answer: Any,
                  steps: Optional[List[str]] = None):
    if steps is None:
        steps = []
    steps = [str(s).strip() for s in steps if str(s).strip()]
    ans_str = str(answer).strip()

    joined = " ".join(steps)
    if ans_str and ans_str not in joined:
        steps.append(f"Final answer: {ans_str}")

    return answer, steps


def verify_and_score_node(node: Any) -> int:
    return AnswerVerifier().verify_node(node)
