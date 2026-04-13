# trace_types.py
# 节点与树的纯数据结构 + 打印逻辑（不依赖大模型）

from dataclasses import dataclass, field
from typing import Optional, List, Dict

import re


@dataclass
class TraceNode:
    id: str                 # 例如 "Q0", "Q0.2.1"
    level: int              # 层级
    text: str               # 节点问题文本
    betti0: Optional[int]   # Betti₀（根为 None）
    parent_id: Optional[str]
    children: List[str] = field(default_factory=list)
    answer: Optional[str] = None     # 节点答案（是否带单位由调用方的 prompt 决定）
    facts: List[str] = field(default_factory=list)  # 路径中可复用的事实（供下层上下文使用）


class TraceTree:
    def __init__(self):
        self.nodes: Dict[str, TraceNode] = {}

    def add_node(self, node: TraceNode):
        self.nodes[node.id] = node
        if node.parent_id and node.parent_id in self.nodes:
            self.nodes[node.parent_id].children.append(node.id)

    # ----- ASCII -----
    def _print_ascii_dfs(self, node_id: str, prefix: str = "", is_last: bool = True):
        node = self.nodes[node_id]
        branch = "└─ " if is_last else "├─ "
        if node.parent_id is None:
            print(f"Root  (Level {node.level} 原始问题)")
            print(f"{node.id}: {node.text}")
            if (node.answer or "").strip():
                print(f"   ↳ 答案：{node.answer}")
            print()
        else:
            if node.betti0 is None:
                meta = ""
            elif node.betti0 <= 1:
                meta = f"〔来自 {node.parent_id}；Betti₀={node.betti0} → 原子，终止〕"
            else:
                meta = f"〔来自 {node.parent_id}；Betti₀={node.betti0} → 继续分解〕"
            print(prefix + branch + f"{node.id}  {meta}")
            print(prefix + ("    " if is_last else "│   ") + node.text)
            if (node.answer or "").strip():
                print(prefix + ("    " if is_last else "│   ") + f"↳ 答案：{node.answer}")
            print()

        n = len(node.children)
        for i, cid in enumerate(node.children):
            last = (i == n - 1)
            next_prefix = prefix
            if node.parent_id is not None:
                next_prefix += "    " if is_last else "│   "
            self._print_ascii_dfs(cid, next_prefix, last)

    def print_ascii(self):
        if "Q0" in self.nodes:
            self._print_ascii_dfs("Q0")
        # 分割线：区分不同问题块
        print("\n" + "=" * 100 + "\n")

    # ----- Mermaid -----
    def _mermaid_lines(self, node_id: str, out: List[str]):
        node = self.nodes[node_id]
        if node.parent_id is None:
            label = f'Level {node.level}: {node.text}'
        else:
            tail = ""
            if node.betti0 is not None:
                tail = f' | Betti₀={node.betti0} ' + ('| Leaf' if node.betti0 <= 1 else '')
            ans = (node.answer or "").strip()
            ans_part = f'\\nAns: {ans}' if ans else ''
            label = f'{node.id} (from {node.parent_id}){tail}\\n{node.text}{ans_part}'
        out.append(f'{node.id}["{label}"]')
        for cid in node.children:
            out.append(f"{node.id} --> {cid}")
            self._mermaid_lines(cid, out)

    def print_mermaid(self):
        if "Q0" not in self.nodes:
            return
        lines: List[str] = []
        self._mermaid_lines("Q0", lines)
        print("```mermaid")
        print("flowchart TD")
        for ln in lines:
            print("    " + ln)
        print("```")
