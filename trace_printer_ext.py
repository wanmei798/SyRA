from trace_types import TraceTree, TraceNode

def _indent(level: int) -> str:
    return "    " * max(0, level)

def _fmt_betti(node: TraceNode) -> str:
    b = getattr(node, "betti0", None)
    if b is None: return ""
    return f"Betti₀={b}"

def _fmt_origin(node: TraceNode) -> str:
    if getattr(node, "parent_id", None):
        return f"来自 {node.parent_id}"
    return ""

def _format_answer_for_display(node: TraceNode) -> str:
    cur = (node.answer or "").strip()
    prev = (getattr(node, "prev_answer", "") or "").strip()
    if prev and prev != cur:
        return f"{prev} (→ {cur})"
    return cur

def print_ascii_with_scores(tree: TraceTree):
    root_id = "Q0" if "Q0" in tree.nodes else next(iter(tree.nodes))
    _print_node(tree, root_id)

def _print_node(tree: TraceTree, nid: str):
    node = tree.nodes[nid]
    ind = _indent(node.level)
    betti = _fmt_betti(node)
    origin = _fmt_origin(node)

    if node.level == 0:
        print("Root  (Level 0 原始问题)")
    title = f"Q{nid[1:]}" if nid.startswith("Q") else nid

    if node.level == 0:
        print(f"{title}: {node.text}")
    else:
        branch = "├─" if _is_not_last_child(tree, node) else "└─"
        cont = "继续分解" if getattr(node, "betti0", 99) > 1 else "原子，终止"
        meta = f"{origin}；{betti} → {cont}".strip("； →")
        print(f"{ind}{branch} {title}  〔{meta}〕")
        print(f"{ind}    {node.text}")

    ans_display = _format_answer_for_display(node)
    score = getattr(node, "score", None)
    if score is None or score < 0:
        print(f"{ind}   ↳ 答案：{ans_display}")
    else:
        try:
            s_int = int(score)
        except Exception:
            s_int = score
        print(f"{ind}   ↳ 答案：{ans_display}  (score={s_int})")

    # 根的“初始完整解题过程”（来自 solve_with_rationale）
    init_steps = getattr(node, "initial_steps_detailed", None)
    if node.level == 0 and init_steps:
        print(f"{ind}   🧩 root initial reasoning：")
        for i, s in enumerate(init_steps, 1):
            print(f"{ind}     ({i}) {s}")

    # 回溯/修复后步骤（若有）
    steps_detailed = getattr(node, "steps_detailed", None)
    if steps_detailed:
        label = "🧩 step by step：" if node.level != 0 or not init_steps else "🔁 repaired step by step："
        print(f"{ind}   {label}")
        for i, s in enumerate(steps_detailed, 1):
            print(f"{ind}     ({i}) {s}")

    # 根：三策（若有）
    if node.level == 0:
        chosen = (getattr(node, "chosen_strategy", "") or "").strip()
        cands = getattr(node, "strategy_candidates", None)

        if isinstance(cands, list) and cands:
            try:
                sorted_cands = sorted(
                    [c for c in cands if isinstance(c, dict)],
                    key=lambda x: float(x.get("score", -1)),
                    reverse=True
                )
            except Exception:
                sorted_cands = [c for c in cands if isinstance(c, dict)]

            print(f"{ind}   🧠 三种解题思路（按答案分降序）：")
            for idx, c in enumerate(sorted_cands, 1):
                approach = (c.get("approach", "") or "").strip()
                ans = (c.get("answer", "") or "").strip()
                sc_ans = c.get("score", None)
                sc_appr = c.get("score_approach", None)

                try:
                    sc_ans_disp = int(sc_ans) if isinstance(sc_ans, (int, float)) else sc_ans
                except Exception:
                    sc_ans_disp = sc_ans
                try:
                    sc_appr_disp = int(sc_appr) if isinstance(sc_appr, (int, float)) else sc_appr
                except Exception:
                    sc_appr_disp = sc_appr

                mark = "  ★ 已选" if approach == chosen else ""
                print(f"{ind}     [{idx}] (ans={sc_ans_disp}, appr={sc_appr_disp})  answer={ans}{mark}")
                print(f"{ind}          approach: {approach}")
        else:
            err = getattr(node, "strategy_error", "")
            raw = getattr(node, "strategy_raw_output", "")
            if err:
                print(f"{ind}   ⚠️ 未能列出三种解题思路（{err}）。")
                if raw:
                    print(f"{ind}      raw_output_preview: {raw}")
            else:
                print(f"{ind}   （无可显示的解题思路）")

    for cid in node.children:
        _print_node(tree, cid)

def _is_not_last_child(tree: TraceTree, node: TraceNode) -> bool:
    if not node.parent_id:
        return False
    parent = tree.nodes[node.parent_id]
    return bool(parent.children) and parent.children[-1] != node.id

def print_ascii_with_score(tree: TraceTree):
    return print_ascii_with_scores(tree)
