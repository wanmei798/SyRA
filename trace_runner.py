# trace_runner.py
from typing import Optional, List, Dict, Any, Tuple
import re
import os, json
import time
from statistics import mean

from trace_types import TraceTree, TraceNode
from trace_solver import gather_context, solve_answer, solve_with_rationale

import necessary_check as nec  # noqa: F401
from extract_important import extract_important_sentences
from betti_pipeline import decompose_question_with_betti
from goal_sentence_extractor import run_pipeline
from necessary_check import batch_is_fact_necessary

from trace_auditor import TraceAuditor
from trace_printer_ext import print_ascii_with_score

from backbone import deepseek_inference
from prompts import get_prompt


_PUNCT_END = re.compile(r"[.?!]+$")


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[.?!]+$", "", s)
    return s


def _is_question_like(s: str) -> bool:
    if not s:
        return False
    if "?" in s:
        return True
    return bool(re.match(
        r"^\s*(how|what|which|who|where|when|why|is|are|was|were|do|does|did|will|would|should|could|can)\b",
        s,
        flags=re.I,
    ))


def _normalize_numbers(text: str) -> str:
    """Normalize numbers like `.5` -> `0.5` to improve extraction stability."""
    if not text:
        return text
    return re.sub(r"(?<!\d)\.(\d)", r"0.\1", text)


def _merge_generators_with_star_units(gens: List[str], ge: Dict[str, Any]) -> List[str]:
    """
    合并 extract_important_sentences 抽的生成元 + goal_sentence_extractor 标记为重要的 units，
    并排除掉问句本身。
    """
    gens = list(gens or [])
    raw_last = ge.get("raw_last_sentence", "") or ""
    clean_q = (ge.get("question_unit") or {}).get("text", "") or ""

    # 如果最后一条其实是问句，就别放在生成元里
    if gens:
        last = gens[-1]
        if _is_question_like(last) or _norm(last) in {_norm(raw_last), _norm(clean_q)}:
            gens = gens[:-1]

    # 来自 goal_sentence_extractor 的 unit 片段中被打星的重要成分
    starred_units = [
        u
        for u, f in zip(ge.get("units", []), ge.get("important_flags", []))
        if f
    ]

    filtered_starred = []
    seen = set(_norm(x) for x in gens)
    q_keys = {_norm(raw_last), _norm(clean_q)}

    for u in starred_units:
        if not u:
            continue
        if _is_question_like(u):
            continue
        if _norm(u) in q_keys:
            continue
        key = _norm(u)
        if key and key not in seen:
            seen.add(key)
            filtered_starred.append(u)

    return gens + filtered_starred


def _synthesize_subq_for_missing_fact(
    *,
    root_question: str,
    missing_fact: str,
    used_generators: List[str],
    temperature: float = 0.2,
    max_tokens: int = 96,
) -> str:
    """
    当覆盖率 R < 阈值时，用 LLM 补一个直接针对缺失 fact 的原子子问题
    """
    fact = (missing_fact or "").strip().strip('"')
    rq = (root_question or "").strip()

    try:
        prompt = get_prompt(
            "PatchFact_to_atomic_subq",
            question=rq,
            missing_fact=fact,
            generators=used_generators,
        )
    except Exception:
        try:
            prompt = get_prompt("Fact_to_atomic_subqs", important_facts=[fact])
        except Exception:
            prompt = (
                "You are decomposing a math word problem into atomic sub-questions.\n"
                "Given the ROOT QUESTION and a specific MISSING FACT that must be covered,\n"
                "write ONE atomic sub-question that directly targets that fact.\n\n"
                f"ROOT QUESTION:\n{rq}\n\nMISSING FACT:\n{fact}\n\n"
                "Write exactly ONE atomic sub-question:"
            )

    try:
        out = (deepseek_inference(prompt, temperature=temperature, max_tokens=max_tokens) or "").strip()
        subq = out.splitlines()[0].strip()
        if not subq.endswith("?"):
            subq = subq.rstrip(".") + "?"
        low = subq.lower()
        if low.startswith(("resolve", "verify", "check", "confirm")):
            subq = subq.partition(":")[-1].strip().strip('"').strip()
            if not subq.endswith("?"):
                subq += "?"
        if len(subq) >= 3:
            return subq
    except Exception:
        pass

    return f"{fact.rstrip('.')}?"


def compute_betti_from_details(details: Dict[str, Any]) -> int:
    """
    Betti₀ = 该子问题需要的必要事实数量（Yes 的数量）。
    - Yes 数量 == 1 -> Betti₀ = 1
    - Yes 数量 > 1  -> Betti₀ = Yes 数量
    - Yes 数量 == 0 -> Betti₀ = 1 (防御性下限)
    """
    if isinstance(details.get("betti0"), int) and details["betti0"] > 0:
        return details["betti0"]

    nec_map = details.get("necessity", {})
    if not isinstance(nec_map, dict) or len(nec_map) == 0:
        return 1

    yes_count = sum(1 for v in nec_map.values() if v is True)
    if yes_count <= 0:
        yes_count = 1
    return yes_count


class _MetricsRecorder:
    """
    统计 & 汇总:
    - 逐题耗时
    - acc_before / acc_after
    - Avg Branch / Avg Depth
    - Avg Length of R
    """

    def __init__(self):
        self.times = []
        self.accs_after = []
        self.accs_before = []
        self.branch_avgs = []
        self.depth_avgs = []
        self.r_lengths = []
        self.per_question = []

    # ✨ 更鲁棒的数字解析：支持 $26.00 → 26.0、"→ 26.0"、带逗号等
    @staticmethod
    def _extract_last_number(text: Optional[str]) -> Optional[float]:
        if text is None:
            return None
        txt = str(text)

        # 去掉常见装饰
        txt = txt.replace("$", " ")
        txt = txt.replace("USD", " ").replace("usd", " ")
        txt = txt.replace(",", "")

        # 抓所有数字（最后一个通常是答案）
        nums = re.findall(r"-?\d+(?:\.\d+)?", txt)
        if not nums:
            return None
        last = nums[-1]
        try:
            return float(last)
        except Exception:
            return None

    def compute_acc(self, pred_answer: Optional[str], gold_answer: Optional[str]) -> int:
        """
        通用模板判分：
        1. 没有 gold -> 0
        2. 能抓到两个数字 -> 数值比，允许 1e-3 误差
        3. 抓不到数字 -> 文本归一化比
        """
        if gold_answer is None or gold_answer == "":
            return 0

        gold_num = self._extract_last_number(gold_answer)
        pred_num = self._extract_last_number(pred_answer)

        # 数值对齐
        if gold_num is not None and pred_num is not None:
            if abs(gold_num - pred_num) < 1e-3:
                return 1
            else:
                return 0

        # 文本回退
        def _norm_text(s: Optional[str]) -> str:
            if s is None:
                return ""
            s = str(s).strip().lower()
            s = re.sub(r"\s+", " ", s)
            s = re.sub(r"[.?!]+$", "", s)
            return s

        if _norm_text(pred_answer) == _norm_text(gold_answer):
            return 1

        return 0

    def _avg_branch_for_tree(self, tree: "TraceTree") -> float:
        """
        改版：这一题的分支数 = “所有真正分叉过的节点的子节点数” / “真正分叉过的节点数”
        也就是：
            avg_branch = total_children_of_internal_nodes / num_internal_nodes
        再由外层把每一题的 avg_branch 做 mean → 就符合“先一棵树，再全局”。
        """
        if not tree or not tree.nodes:
            return 0.0

        total_children = 0
        internal_nodes = 0

        for node in tree.nodes.values():
            # 优先用 node.children；如果没有，就从整棵树里捞 parent_id == node.id 的
            children = getattr(node, "children", None)
            if children is None:
                # 回退：有的实现不挂 children，只记录 parent_id
                children = [n for n in tree.nodes.values() if getattr(n, "parent_id", None) == node.id]

            c = len(children or [])
            if c > 0:
                internal_nodes += 1
                total_children += c

        if internal_nodes == 0:
            return 0.0

        return total_children / internal_nodes

    def _avg_depth_for_tree(self, tree: "TraceTree") -> float:
        """
        改版：这一题的深度 = 这棵树里出现过的最大 level
        再由外层把每一题的这个“最大深度”做 mean → 就符合“先一棵树，再全局”。
        """
        if not tree or not tree.nodes:
            return 0.0

        max_level = 0
        for node in tree.nodes.values():
            lvl = getattr(node, "level", 0)
            if lvl > max_level:
                max_level = lvl

        return float(max_level)

    def _reasoning_chain_text(self, root) -> str:
        """
        推理链 R:
        优先 chosen_strategy → steps_detailed → initial_steps_detailed
        """
        if root is None:
            return ""
        if getattr(root, "chosen_strategy", None):
            return str(getattr(root, "chosen_strategy"))
        if getattr(root, "steps_detailed", None):
            return "\n".join([str(s) for s in (getattr(root, "steps_detailed") or [])])
        if getattr(root, "initial_steps_detailed", None):
            return "\n".join([str(s) for s in (getattr(root, "initial_steps_detailed") or [])])
        return ""

    def record_one_question(
        self,
        *,
        question: str,
        gold_answer: str,
        root_node,
        tree,
        runtime_sec: float,
    ):
        final_answer = getattr(root_node, "answer", None)
        prev_answer = getattr(root_node, "prev_answer", None)

        acc_after  = self.compute_acc(final_answer, gold_answer)
        acc_before = self.compute_acc(prev_answer, gold_answer)

        # ✅ 这里已经是“这一题”的分支数 / 深度
        avg_branch = self._avg_branch_for_tree(tree)
        avg_depth  = self._avg_depth_for_tree(tree)

        chain_text = self._reasoning_chain_text(root_node)
        r_len = len(chain_text)

        # ✅ 再把“这一题”的指标塞进全局列表 → 后面 dump_global_summary 再做平均
        self.times.append(runtime_sec)
        self.accs_after.append(acc_after)
        self.accs_before.append(acc_before)
        self.branch_avgs.append(avg_branch)
        self.depth_avgs.append(avg_depth)
        self.r_lengths.append(r_len)

        self.per_question.append({
            "question": question,
            "gold_answer": gold_answer,
            "pred_answer_before": prev_answer,
            "pred_answer_after": final_answer,
            "acc_before": acc_before,
            "acc_after": acc_after,
            "runtime_sec": runtime_sec,
            "avg_branch": avg_branch,
            "avg_depth": avg_depth,
            "r_length": r_len,
        })

    def dump_global_summary(self, out_path_summary: str):
        def _safe_mean(vals: List[float]) -> float:
            return mean(vals) if vals else 0.0

        summary = {
            "avg_runtime_sec": _safe_mean(self.times),
            "avg_acc_before": _safe_mean(self.accs_before),
            "avg_acc_after":  _safe_mean(self.accs_after),
            "overall_acc_before": (sum(self.accs_before)/len(self.accs_before) if self.accs_before else 0.0),
            "overall_acc_after":  (sum(self.accs_after)/len(self.accs_after)   if self.accs_after  else 0.0),
            "avg_branch": _safe_mean(self.branch_avgs),
            "avg_depth":  _safe_mean(self.depth_avgs),
            "avg_length_of_R": _safe_mean(self.r_lengths),
            "num_questions": len(self.accs_after),
        }

        try:
            os.makedirs(os.path.dirname(out_path_summary), exist_ok=True)
            with open(out_path_summary, "w", encoding="utf-8") as wf:
                wf.write(json.dumps(summary, ensure_ascii=False, default=str, indent=2))
        except Exception as e:
            print(f"[runner] WARN: failed to write summary metrics: {e}")

        # 逐题详细
        try:
            detail_path = out_path_summary.replace(".json", "_per_question.jsonl")
            with open(detail_path, "w", encoding="utf-8") as wf:
                for row in self.per_question:
                    wf.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            print(f"[runner] WARN: failed to write per-question metrics: {e}")


def compute_layerwise_avg_branch_excl_last(tree: TraceTree) -> float:
    """
    计算“按层的平均分支数，然后排除掉最后一层（通常是叶子层）再取平均”的指标。

    步骤：
    1. 按 level 把节点分组
    2. 每一层计算：这一层所有节点的子节点数之和 / 这一层节点数量
    3. 丢掉最大 level 那一层
    4. 对剩下的层的平均值再取平均
    """
    if not tree or not tree.nodes:
        return 0.0

    level_to_nodes: Dict[int, List[TraceNode]] = {}
    for node in tree.nodes.values():
        lvl = getattr(node, "level", 0)
        level_to_nodes.setdefault(lvl, []).append(node)

    if not level_to_nodes:
        return 0.0

    max_level = max(level_to_nodes.keys())

    layer_avgs: List[float] = []
    for lvl, nodes_in_lvl in level_to_nodes.items():
        if lvl == max_level:
            continue
        if not nodes_in_lvl:
            continue
        child_counts = [len(n.children) for n in nodes_in_lvl]
        layer_avg = sum(child_counts) / len(nodes_in_lvl)
        layer_avgs.append(layer_avg)

    if not layer_avgs:
        return 0.0

    return sum(layer_avgs) / len(layer_avgs)


class DecompositionRunner:
    def __init__(
        self,
        trace_tree: Optional[TraceTree] = None,
        strict_retain_enabled: bool = True,
        retain_threshold: float = 1.0,
        strict_mode: str = "patch",
        max_retries: int = 1,
        stop_if_full_cover_no_new: bool = True,
        eps: float = 1e-8,
        **kwargs,
    ):
        self.trace_tree = trace_tree
        self.strict_retain_enabled = strict_retain_enabled
        self.retain_threshold = retain_threshold
        self.strict_mode = strict_mode
        self.max_retries = max_retries
        self.stop_if_full_cover_no_new = stop_if_full_cover_no_new
        self.eps = eps
        self._retry_counter: Dict[str, int] = {}

        self._root_question: str = ""
        self._global_generators: List[str] = []

        self._last_sim_threshold = 0.3
        self._last_st_device = ""
        self._last_drop_against = "both"

    def run_one_pass(
        self,
        question: str,
        sim_threshold: float,
        st_device: str,
        drop_against: str,
        depth: int,
        context_generators: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        prefix = f"【Level {depth}】 "

        question_norm = _normalize_numbers(question)

        ge = run_pipeline(question_norm)
        clean_q = ge["question_unit"]["text"]
        raw_last = ge["raw_last_sentence"]

        extracted_generators = extract_important_sentences(question_norm)
        merged_generators = _merge_generators_with_star_units(extracted_generators, ge)

        used_generators = merged_generators
        used_from_context = False

        if not used_generators:
            if context_generators:
                used_generators = list(context_generators)
                used_from_context = True
            elif self._global_generators:
                used_generators = list(self._global_generators)
                used_from_context = True

        if depth == 0:
            self._global_generators = list(used_generators)

        print(prefix + "🧩 原始问题：")
        print(prefix + question + "\n")

        print(prefix + "📌 提取的重要句子（生成元）：")
        if used_generators:
            for s in used_generators:
                print(prefix + f"- {s}")
            if used_from_context:
                print(prefix + "（↑ 无法从当前子问题直接抽取；使用上层传入/全局的事实子集）")
        else:
            print(prefix + "(无)")

        print(f"\n{prefix}🎯 提问句（原始最后一句）: {raw_last}")
        print(f"{prefix}🎯 提问句（清洗后）    : {clean_q}\n")

        results = decompose_question_with_betti(
            question=question_norm,
            important_sentences=used_generators,
            model=None,
            sim_threshold=sim_threshold,
            clean_question_for_filter=clean_q,
            raw_question_for_filter=raw_last,
            st_device=(st_device or None),
            q_filter_mode="llm",
            drop_against=drop_against,
            debug_level_prefix=prefix,
        )

        return results, used_generators

    def _check_and_repair_coverage(
        self,
        *,
        question: str,
        results: List[Dict[str, Any]],
        depth: int,
        base_context_gens: List[str],
        cur_id: Optional[str],
    ) -> Tuple[List[Dict[str, Any]], float, set, set]:
        prefix = f"【Level {depth}】 "
        eps = self.eps

        parent_flags = batch_is_fact_necessary(question, base_context_gens) if base_context_gens else []
        G_parent = {g for g, keep in zip(base_context_gens, parent_flags) if keep}

        G_children = set()
        for item in results:
            facts_yes = item.get("necessary_facts", []) or []
            for f in facts_yes:
                if f and f.strip():
                    G_children.add(f.strip())

        inter = len(G_parent & G_children)
        R = inter / (len(G_parent) + eps) if len(G_parent) > 0 else 1.0
        new_cnt = len(G_children - G_parent)
        missing_set = G_parent - G_children
        missing = list(missing_set)

        if len(G_parent) == 0:
            print(prefix + "ℹ️ 父层无必要生成元（|G_parent|=0），视为覆盖完整。")
            return results, R, G_parent, G_children

        tiny = 1e-12
        if (R + tiny) >= self.retain_threshold or len(missing) == 0:
            print(prefix + f"✅ 覆盖完整：R={R:.3f} | 新增生成元数={new_cnt}")
            return results, R, G_parent, G_children

        if not self.strict_retain_enabled:
            print(prefix + f"✅ 覆盖规则未启用（R={R:.3f} | 缺失={missing}）")
            return results, R, G_parent, G_children

        print(prefix + f"❗ 覆盖不完整：R={R:.3f}，缺失生成元 = {missing}")

        if self.strict_mode == "patch":
            patched_children = []
            for m in missing:
                subq = _synthesize_subq_for_missing_fact(
                    root_question=self._root_question,
                    missing_fact=m,
                    used_generators=base_context_gens,
                    temperature=0.2,
                    max_tokens=96,
                )
                patched_children.append({
                    "subq": subq,
                    "necessary_facts": [m],
                    "necessity_detail": [(m, True)],
                    "betti0": 1,
                })
            results.extend(patched_children)

            G_children |= missing_set
            R_new = 1.0
            new_cnt_after = len(G_children - G_parent)
            print(prefix + f"🩹 补丁完成：R={R_new:.3f} | 新增生成元数={new_cnt_after}")
            return results, R_new, G_parent, G_children

        return results, R, G_parent, G_children

    def recursive_decompose(
        self,
        question: str,
        sim_threshold: float = 0.3,
        st_device: str = "",
        drop_against: str = "both",
        depth: int = 0,
        max_depth: int = 5,
        parent_generators: Optional[List[str]] = None,
        *,
        cur_id: Optional[str] = None,
    ) -> bool:
        prefix = f"【Level {depth}】 "

        self._last_sim_threshold = sim_threshold
        self._last_st_device = st_device
        self._last_drop_against = drop_against

        if depth == 0:
            self._root_question = question

        results, current_generators = self.run_one_pass(
            question=question,
            sim_threshold=sim_threshold,
            st_device=st_device,
            drop_against=drop_against,
            depth=depth,
            context_generators=parent_generators,
        )

        if depth == 0:
            base_context_gens = list(self._global_generators)
        else:
            base_context_gens = list(parent_generators or self._global_generators or current_generators or [])

        if self.trace_tree is not None and depth == 0:
            rid = cur_id or "Q0"
            cur_id = rid

            root_context = gather_context(
                root_question=self._root_question,
                current_generators=base_context_gens,
                parent_node_id=None,
                tree=self.trace_tree,
            )
            final_ans, init_steps = solve_with_rationale(question, context=root_context)

            node = TraceNode(
                id=rid,
                level=depth,
                text=question,
                betti0=None,
                parent_id=None,
                answer=final_ans,
                facts=list(base_context_gens),
            )
            setattr(node, "initial_steps_detailed", list(init_steps or []))
            self.trace_tree.add_node(node)

        results, R, G_parent, G_children = self._check_and_repair_coverage(
            question=question,
            results=results,
            depth=depth,
            base_context_gens=base_context_gens,
            cur_id=cur_id,
        )

        subq_ctx_map: Dict[int, List[str]] = {}

        if self.trace_tree is not None and cur_id is not None:
            child_idx = 0
            for item in results:
                subq = item.get("subq", "")
                if not subq:
                    continue

                raw_betti = item.get("betti0", None)
                nec_facts_subset = list(item.get("necessary_facts", []) or [])

                child_idx += 1
                child_id = f"{cur_id}.{child_idx}"

                subq_ctx_map[child_idx] = nec_facts_subset

                ctx_for_child = gather_context(
                    root_question=self._root_question,
                    current_generators=(nec_facts_subset if nec_facts_subset else base_context_gens),
                    parent_node_id=cur_id,
                    tree=self.trace_tree,
                )

                parent_facts = list(self.trace_tree.nodes[cur_id].facts)
                merged_facts = list(dict.fromkeys(parent_facts + (nec_facts_subset if nec_facts_subset else base_context_gens)))

                self.trace_tree.add_node(
                    TraceNode(
                        id=child_id,
                        level=depth + 1,
                        text=subq,
                        betti0=raw_betti,
                        parent_id=cur_id,
                        answer=solve_answer(subq, context=ctx_for_child),
                        facts=merged_facts,
                    )
                )

        need_more: List[Dict[str, Any]] = []
        for idx, item in enumerate(results, 1):
            subq = item.get("subq", "").strip()
            if not subq:
                continue

            necessity_detail = item.get("necessity_detail", [])
            if not necessity_detail:
                neces_yes = item.get("necessary_facts", []) or []
                necessity_detail = [(f, True) for f in neces_yes]

            necessity_map = {f: bool(flag) for (f, flag) in necessity_detail}

            betti0_fixed = compute_betti_from_details({"necessity": necessity_map})

            item["betti0"] = betti0_fixed
            if self.trace_tree is not None and cur_id is not None:
                node_id = f"{cur_id}.{idx}"
                if node_id in self.trace_tree.nodes:
                    self.trace_tree.nodes[node_id].betti0 = betti0_fixed

            if betti0_fixed > 1:
                need_more.append({
                    "idx": idx,
                    "subq": subq,
                    "betti0": betti0_fixed,
                })

        if depth >= max_depth:
            print(prefix + f"⛔ 已达到最大递归深度（max_depth={max_depth}）。\n")
            return False

        if not need_more:
            print(prefix + "✅ 该层的所有保留子问题均已原子化（Betti₀ == 1）。\n")
            return False

        for it in need_more:
            idx = it["idx"]
            subq_text = it["subq"]
            betti_val = it["betti0"]

            this_child_ctx_facts = subq_ctx_map.get(idx, [])
            if not this_child_ctx_facts:
                this_child_ctx_facts = base_context_gens

            print("\n" + "=" * 100)
            print(prefix + f"🔁 对保留子问题 {idx} 继续分解（当前 Betti₀={betti_val}）:")
            print(prefix + f"Q: {subq_text}")
            if this_child_ctx_facts:
                print(prefix + "将把下列必要事实子集作为此子问题的上下文：")
                for g in this_child_ctx_facts:
                    print(prefix + f"- {g}")
            else:
                print(prefix + "（警告）此子问题没有检测到必要事实子集；将退回父层上下文）")

            self.recursive_decompose(
                question=subq_text,
                sim_threshold=self._last_sim_threshold,
                st_device=self._last_st_device,
                drop_against=self._last_drop_against,
                depth=depth + 1,
                max_depth=max_depth,
                parent_generators=this_child_ctx_facts,
                cur_id=(f"{cur_id}.{idx}" if cur_id else None),
            )

        return True

    def _dump_tree_to_file(
        self,
        *,
        path: str,
        audit: bool,
    ):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        import sys
        old_stdout = sys.stdout
        try:
            with open(path, "w", encoding="utf-8") as fout:
                sys.stdout = fout
                if audit:
                    print_ascii_with_score(self.trace_tree)
                else:
                    self.trace_tree.print_ascii()
        finally:
            sys.stdout = old_stdout

        print(f"[runner] wrote full tree to {path}")

    def run_dataset(
        self,
        data_path: str,
        limit: int,
        sim_threshold: float,
        st_device: str,
        drop_against: str,
        max_depth: int,
        print_ascii: bool = True,
        print_mermaid: bool = False,
        audit: bool = False,
        verify_threshold: float = 90.0,
        refine_rounds: int = 1,
        include_child_answers_in_context: bool = True,
    ):
        print(
            f"[runner] audit mode: {audit}, verify_threshold={verify_threshold}, "
            f"refine_rounds={refine_rounds}, include_child_answers_in_context={include_child_answers_in_context}"
        )

        metrics = _MetricsRecorder()

        count = 0
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if limit and count >= limit:
                    break

                try:
                    obj = json.loads(line)
                except Exception:
                    continue

                q = obj.get("question", "")
                q = q.strip() if isinstance(q, str) else ""
                if not q:
                    continue

                gold_answer = obj.get("answer", "")
                gold_answer = gold_answer.strip() if isinstance(gold_answer, str) else gold_answer

                start_time = time.time()

                self.trace_tree = TraceTree()
                self._global_generators = []

                self.recursive_decompose(
                    question=q,
                    sim_threshold=sim_threshold,
                    st_device=st_device,
                    drop_against=drop_against,
                    depth=0,
                    max_depth=max_depth,
                    parent_generators=None,
                    cur_id="Q0",
                )

                if audit:
                    print("[runner] running TraceAuditor.audit(...)")
                    auditor = TraceAuditor(
                        verify_threshold=verify_threshold,
                        refine_rounds=refine_rounds,
                        include_child_answers_in_context=include_child_answers_in_context,
                        strategy_trigger_below=101,
                        allow_strategy_without_hints=True,
                    )
                    auditor.audit(self.trace_tree)

                if print_ascii:
                    tree_dump_path = os.path.join("result", "gsm8k", f"tree_{count}.txt")
                    self._dump_tree_to_file(
                        path=tree_dump_path,
                        audit=audit,
                    )

                if print_mermaid:
                    mermaid_path = os.path.join("result", "gsm8k", f"tree_{count}.mermaid.txt")
                    os.makedirs(os.path.dirname(mermaid_path), exist_ok=True)
                    import sys
                    old_stdout = sys.stdout
                    try:
                        with open(mermaid_path, "w", encoding="utf-8") as fout:
                            sys.stdout = fout
                            self.trace_tree.print_mermaid()
                    finally:
                        sys.stdout = old_stdout
                    print(f"[runner] wrote mermaid graph to {mermaid_path}")

                elapsed = time.time() - start_time

                root = self.trace_tree.nodes.get("Q0") if "Q0" in self.trace_tree.nodes else None

                metrics.record_one_question(
                    question=q,
                    gold_answer=gold_answer,
                    root_node=root,
                    tree=self.trace_tree,
                    runtime_sec=elapsed,
                )

                # === 单题预测写盘 ===
                out_path = "result/gsm8k/predictions_gsm8k_7B.jsonl"
                wrong_path = "result/gsm8k/wrong_cases.jsonl"
                try:
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)

                    final_answer = getattr(root, "answer", None) if root else None
                    prev_answer = getattr(root, "prev_answer", None) if root else None

                    acc_before_val = metrics.compute_acc(prev_answer, gold_answer)
                    acc_after_val  = metrics.compute_acc(final_answer, gold_answer)

                    r_chain_text = metrics._reasoning_chain_text(root)
                    r_length_val = len(r_chain_text)

                    rec = {
                        "question": q,
                        "gold_answer": gold_answer,
                        "answer_before": prev_answer,
                        "answer_final": final_answer,
                        "acc_before": acc_before_val,
                        "acc_after": acc_after_val,
                        "runtime_sec": elapsed,
                        "avg_branch": metrics._avg_branch_for_tree(self.trace_tree),
                        "avg_depth": metrics._avg_depth_for_tree(self.trace_tree),
                        "r_length": r_length_val,
                        "score": getattr(root, "score", None) if root else None,
                        "verify_notes": getattr(root, "verify_notes", None) if root else None,
                        "initial_steps": getattr(root, "initial_steps_detailed", None) if root else None,
                        "repaired_steps": getattr(root, "steps_detailed", None) if root else None,
                        "strategy_candidates": getattr(root, "strategy_candidates", None) if root else None,
                        "chosen_strategy": getattr(root, "chosen_strategy", None) if root else None,
                        "strategy_error": getattr(root, "strategy_error", None) if root else None,
                    }

                    # 写 predictions
                    with open(out_path, "a", encoding="utf-8") as wf:
                        wf.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

                    # 🔴 如果最终答案错了，写进 wrong_cases.jsonl
                    if acc_after_val == 0:
                        os.makedirs(os.path.dirname(wrong_path), exist_ok=True)
                        wrong_rec = {
                            "question": q,
                            "gold_answer": gold_answer,
                            "pred_answer": final_answer,
                            "pred_answer_before": prev_answer,
                            "elapsed": elapsed,
                            "tree_file": f"result/gsm8k/tree_{count}.txt",
                        }
                        with open(wrong_path, "a", encoding="utf-8") as wf:
                            wf.write(json.dumps(wrong_rec, ensure_ascii=False) + "\n")

                except Exception as e:
                    print(f"[runner] WARN: failed to write prediction to JSONL: {e}")

                # === 每跑完一条数据后，实时更新 summary ===
                summary_out_path = "result/gsm8k/metrics_summary.json"
                metrics.dump_global_summary(summary_out_path)

                # === 计算“按层平均、排除最后一层”的分支数，并写回同一份 summary ===
                layer_avg_branch = compute_layerwise_avg_branch_excl_last(self.trace_tree)
                try:
                    with open(summary_out_path, "r", encoding="utf-8") as rf:
                        cur_summary = json.load(rf)
                except Exception:
                    cur_summary = {}
                cur_summary["layerwise_avg_branch_excl_last"] = layer_avg_branch
                try:
                    with open(summary_out_path, "w", encoding="utf-8") as wf:
                        wf.write(json.dumps(cur_summary, ensure_ascii=False, indent=2))
                except Exception as e:
                    print(f"[runner] WARN: failed to update summary with layerwise metric: {e}")

                # 控制台输出一版
                print("\n📊 当前进度统计结果:")
                print(json.dumps(cur_summary, indent=2, ensure_ascii=False))

                count += 1

        # 最后再写一遍（冗余但稳）
        summary_out_path = "result/gsm8k/metrics_summary_7B.json"
        metrics.dump_global_summary(summary_out_path)
