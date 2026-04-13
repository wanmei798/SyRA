# atomic_decomposition.py
# -*- coding: utf-8 -*-
"""
纯结构化分解：
- 不调用 solve_answer，不建 TraceTree，不审计
- 递归直到所有叶子满足 Betti₀ == 1
- Betti₀ = 该子问题所需的必要事实(Yes)的数量，最少为1
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, Any, List, Optional
import json


@dataclass
class DecompositionNode:
    question_text: str
    betti0: Optional[int] = None
    is_atomic: bool = False
    details: Dict[str, Any] = field(default_factory=dict)
    children: List["DecompositionNode"] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["children"] = [c.to_dict() for c in self.children]
        return d


def compute_betti_from_details(details: Dict[str, Any]) -> int:
    """
    Betti₀ = 必要事实(True)的数量；至少返回1。
    details["necessity"] = {fact_sentence: True/False, ...}
    """
    if isinstance(details.get("betti0"), int) and details["betti0"] > 0:
        return details["betti0"]

    nec_map = details.get("necessity", {})
    if not isinstance(nec_map, dict) or len(nec_map) == 0:
        return 1

    yes_cnt = sum(1 for v in nec_map.values() if v is True)
    if yes_cnt <= 0:
        yes_cnt = 1
    return yes_cnt


# single_pass 的函数签名
SinglePassFn = Callable[[str, Dict[str, Any], Dict[str, Any]], List[Dict[str, Any]]]
"""
要求 single_pass 返回的列表格式类似：
[
  {
    "question": "How many eggs does she have left to sell every day?",
    "details": {
        "necessity": {
            "Janet’s ducks lay 16 eggs per day.": True,
            "She eats three for breakfast every morning.": True,
            "She bakes muffins with four.": True,
            "She sells the remainder at $2 each.": False
        }
    },
    "betti0": 3   # 可以不给；我们会自己用 details 重新算
  },
  ...
]
"""


def expand_until_atomic(
    single_pass: SinglePassFn,
    root_question: str,
    global_context: Dict[str, Any],
    runner_cfg: Optional[Dict[str, Any]] = None,
    max_depth: int = 12,
) -> DecompositionNode:
    """
    递归展开整棵树：
    - 对 root_question 跑 single_pass() 生成一层子问题
    - 对每个子问题:
        betti0 = # of necessary True
        betti0 == 1 -> 叶子
        betti0 > 1  -> 继续递归
    - global_context 在所有深度保持同一份（原始问题全量事实）
    """
    if runner_cfg is None:
        runner_cfg = {}

    layer = single_pass(root_question, global_context, runner_cfg)

    # 如果没有子问题，说明 root_question 自身就是原子问
    if not layer:
        return DecompositionNode(
            question_text=root_question,
            betti0=1,
            is_atomic=True,
            details={"note": "no_subquestions_returned"},
            children=[],
        )

    children_nodes: List[DecompositionNode] = []

    for item in layer:
        subq_text = str(item.get("question", "")).strip()
        if not subq_text:
            continue

        details = item.get("details", {}) or {}

        # 重新算 betti0（Yes个数）
        betti_val = item.get("betti0")
        if not (isinstance(betti_val, int) and betti_val > 0):
            betti_val = compute_betti_from_details(details)

        is_atomic_flag = (betti_val == 1)

        if (not is_atomic_flag) and max_depth > 0:
            deeper = expand_until_atomic(
                single_pass=single_pass,
                root_question=subq_text,
                global_context=global_context,
                runner_cfg=runner_cfg,
                max_depth=max_depth - 1,
            )

            if deeper.betti0 is None:
                deeper.betti0 = betti_val
            deeper.details = {**details, **(deeper.details or {})}

            children_nodes.append(deeper)
        else:
            leaf = DecompositionNode(
                question_text=subq_text,
                betti0=betti_val,
                is_atomic=True,
                details=details,
                children=[],
            )
            children_nodes.append(leaf)

    return DecompositionNode(
        question_text=root_question,
        betti0=None,
        is_atomic=False,
        details={"note": "root_or_composite"},
        children=children_nodes,
    )


def to_json(node: DecompositionNode) -> str:
    return json.dumps(node.to_dict(), ensure_ascii=False, indent=2)


def pretty_print_tree(node: DecompositionNode, indent: int = 0) -> str:
    pad = "  " * indent
    mark = "✅" if node.is_atomic else "➜"
    betti_str = f"(Betti={node.betti0})" if node.betti0 is not None else ""
    lines = [f"{pad}{mark} Q: {node.question_text} {betti_str}".rstrip()]

    det = node.details or {}
    nec_map = det.get("necessity", {})
    if isinstance(nec_map, dict) and nec_map:
        yes_cnt = sum(1 for v in nec_map.values() if v is True)
        lines.append(f"{pad}   · necessary_fact_count: {yes_cnt}")

    for c in node.children:
        lines.append(pretty_print_tree(c, indent + 1))

    return "\n".join(lines)
