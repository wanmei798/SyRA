from __future__ import annotations

import json
import re
import ast
from typing import Any, List, Optional

from prompts import get_prompt
from backbone import deepseek_inference
from answer_verifier import score_answer_with_steps


class TraceAuditor:
    """
    Audits a TraceTree:
      - verifies root's initial reasoning
      - if score below threshold (or configured), runs multi-strategy selection
      - robustly collects step_hints; if empty, falls back to root steps or question numbers
    """

    def __init__(self,
                 verify_threshold: float = 90.0,
                 refine_rounds: int = 1,
                 include_child_answers_in_context: bool = True,
                 strategy_trigger_below: int = 101,  # 101 ensures "always run strategies"
                 allow_strategy_without_hints: bool = True):
        self.verify_threshold = max(0, min(100, int(verify_threshold)))
        self.refine_rounds = max(0, int(refine_rounds))
        self.include_child_answers_in_context = bool(include_child_answers_in_context)
        self.strategy_trigger_below = int(strategy_trigger_below)
        self.allow_strategy_without_hints = bool(allow_strategy_without_hints)

    # ---------- utils ----------

    def _root(self, tree) -> Any:
        return tree.nodes.get("Q0") if "Q0" in tree.nodes else tree.nodes[next(iter(tree.nodes))]

    def _children_of(self, tree, nid: str) -> List[Any]:
        out = []
        for node_id, node in tree.nodes.items():
            if getattr(node, "parent_id", None) == nid:
                out.append(node)
        return out

    def _numbers_from_text(self, s: str) -> List[str]:
        # normalize common compact decimals like ".5" -> "0.5"
        s = s.replace(".5", "0.5")
        return re.findall(r"-?\d+(?:\.\d+)?", s)

    def _collect_step_hints(self, tree, root) -> List[str]:
        hints: List[str] = []

        # (1) child answers (preferred)
        if self.include_child_answers_in_context:
            for ch in self._children_of(tree, root.id):
                a = (getattr(ch, "answer", "") or "").strip()
                q = (getattr(ch, "text", "") or "").strip()
                if a and a.lower() != "insufficient information":
                    hints.append(f"[FACT] {q} → {a}")

        # (2) root initial steps
        if not hints:
            init_steps = getattr(root, "initial_steps_detailed", None) or []
            for s in init_steps:
                s = (s or "").strip()
                if s:
                    hints.append(s)

        # (3) question backoff: extract numeric fragments
        if not hints:
            q = getattr(root, "text", "") or ""
            nums = self._numbers_from_text(q)
            for n in nums[:6]:
                hints.append(f"[FACT] {n}")

        return hints

    # --------- robust JSON extraction ---------

    _FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```", re.I)
    _JSON_CHUNK_RE = re.compile(r"(\[[\s\S]*?\]|\{[\s\S]*?\})")

    def _strip_fences(self, s: str) -> str:
        s = s.strip()
        m = self._FENCE_RE.search(s)
        if m:
            return m.group(1).strip()
        return s

    def _mild_json_fix(self, s: str) -> str:
        """
        Attempt small, safe fixes:
        - Remove trailing commas before ] or }
        - Replace single quotes with double quotes when it's obviously a JSON-like list/dict
        """
        s2 = s

        # remove trailing commas like ", ]" or ", }"
        s2 = re.sub(r",\s*(\])", r"\1", s2)
        s2 = re.sub(r",\s*(\})", r"\1", s2)

        # if looks like json-ish but with single quotes, try convert single->double
        if ("'" in s2) and (s2.strip().startswith(("[", "{")) and s2.strip().endswith(("]", "}"))):
            # naive but useful
            s2 = re.sub(r"(?<!\\)'", '"', s2)

        return s2

    def _try_load_json(self, s: str) -> Optional[Any]:
        try:
            return json.loads(s)
        except Exception:
            pass
        # mild fix path
        s2 = self._mild_json_fix(s)
        if s2 != s:
            try:
                return json.loads(s2)
            except Exception:
                pass
        # literal_eval as last resort (only if starts with [ or {)
        t = s.strip()
        if t.startswith(("[", "{")) and t.endswith(("]", "}")):
            try:
                obj = ast.literal_eval(t)
                return obj
            except Exception:
                pass
        return None

    def _json_extract(self, raw: str) -> Any:
        """
        Robustly extract the first usable JSON value from a possibly noisy model output.
        Preference order:
          1) a JSON list of length 3 (the expected output)
          2) any non-empty JSON list
          3) any JSON object
        """
        if not isinstance(raw, str):
            raise ValueError("Model output is not a string")

        text = self._strip_fences(raw)

        # direct attempt
        obj = self._try_load_json(text)
        if obj is not None:
            return obj

        # search chunks
        candidates = []
        for m in self._JSON_CHUNK_RE.finditer(text):
            chunk = m.group(1).strip()
            candidates.append(chunk)

        # try all candidates in order; prefer lists
        lists: List[Any] = []
        objs: List[Any] = []
        for c in candidates:
            parsed = self._try_load_json(c)
            if parsed is None:
                continue
            if isinstance(parsed, list):
                lists.append(parsed)
            elif isinstance(parsed, dict):
                objs.append(parsed)

        # 1) prefer a list of length 3
        for li in lists:
            if len(li) == 3:
                return li
        # 2) else any non-empty list
        for li in lists:
            if len(li) > 0:
                return li
        # 3) else any object
        if objs:
            return objs[0]

        # if still nothing, raise with preview
        raise ValueError("Could not extract valid JSON from model output.")

    # ---------- main ----------

    def audit(self, tree) -> None:
        root = self._root(tree)

        # 1) verify root based on its initial steps (or repaired steps)
        steps = getattr(root, "initial_steps_detailed", None) \
                or getattr(root, "steps_detailed", None) \
                or []
        sc, notes = score_answer_with_steps(getattr(root, "text", ""),
                                            getattr(root, "answer", ""),
                                            steps)
        try:
            root.score = int(sc)
            root.verify_notes = notes
        except Exception:
            pass

        # 2) decide whether to run multi-strategy
        run_strategies = (root.score < self.strategy_trigger_below) or (root.score < self.verify_threshold)
        if not run_strategies:
            return

        # 3) collect step hints with robust fallbacks
        step_hints = self._collect_step_hints(tree, root)

        if not step_hints and not self.allow_strategy_without_hints:
            try:
                root.strategy_error = "no_hints_collected"
            except Exception:
                pass
            return

        # 4) ask for 3 distinct strategies
        raw = ""
        try:
            prompt = get_prompt(
                "MultiStrategy_FromChildren",
                question=getattr(root, "text", ""),
                step_hints=step_hints,
                context=""
            )

            raw = (deepseek_inference(prompt, temperature=0.2, max_tokens=900) or "").strip()
            items = self._json_extract(raw)

            if not isinstance(items, list) or len(items) == 0:
                raise ValueError("empty or non-list strategies")

            # 5) score and select
            rated = []
            for it in items:
                # robust type handling: ensure strings before .strip()
                approach = str(it.get("approach", "") or "").strip()
                answer = str(it.get("answer", "") or "").strip()

                # crude steps extraction from approach text for rule scoring
                steps_lines = [ln.strip() for ln in re.split(r"[\n\r]+", approach) if ln.strip()]
                sc_app, _ = score_answer_with_steps(getattr(root, "text", ""), answer, steps_lines)

                # Optional approach-quality score via LLM; if fails, fall back to rule score
                try:
                    j = get_prompt(
                        "Score_Strategy_Approach",
                        question=getattr(root, "text", ""),
                        step_hints=step_hints,
                        approach=approach
                    )
                    raw2 = (deepseek_inference(j, temperature=0.2, max_tokens=256) or "").strip()
                    m2 = re.search(r"\{.*\}", raw2, flags=re.S)
                    obj2 = json.loads(m2.group(0) if m2 else raw2)
                    sc_quality = int(obj2.get("approach_score", sc_app))
                except Exception:
                    sc_quality = sc_app

                rated.append({
                    "approach": approach,
                    "answer": answer,
                    "score": sc_app,
                    "score_approach": sc_quality
                })

            if not rated:
                raise ValueError("no rated strategies")

            rated.sort(key=lambda x: (x.get("score", 0), x.get("score_approach", 0)), reverse=True)

            # write back
            try:
                root.strategy_candidates = rated
                root.chosen_strategy = rated[0]["approach"]
            except Exception:
                pass

            # update root answer if best candidate is strong
            best = rated[0]
            new_answer = (best.get("answer", "") or "").strip()
            if new_answer:
                try:
                    root.prev_answer = getattr(root, "answer", "")
                    root.answer = new_answer
                except Exception:
                    pass
                # re-score after update
                sc2, _ = score_answer_with_steps(getattr(root, "text", ""),
                                                 getattr(root, "answer", ""),
                                                 steps)
                try:
                    root.score = max(int(root.score), int(sc2))
                except Exception:
                    pass

        except Exception as e:
            try:
                root.strategy_error = f"parse_or_generate_error: {e}"
                root.strategy_raw_output = (raw[:600] if isinstance(raw, str) else "")
            except Exception:
                pass
