# reanalyzer.py
# 目的：
#   对“✅ 整理出的保留子问题”逐条重新走一遍完整分解流程：
#   (1) 提取重要句子（生成元）
#   (2) 调用 betti_pipeline.decompose_question_with_betti（其内部会打印：原题分解子问题(无/有解析)、合并、属于关系筛选、必要性与 Betti₀ 等）
#   (3) 收集该轮最终的“保留子问题”（通过返回的 results 列表里的 'subq' 字段）
#
# 依赖：
#   - betti_pipeline.decompose_question_with_betti
#   - extract_important.py 中的提取函数（名称不确定，做了多重兼容）

from typing import List, Dict, Iterable, Tuple

# ---- 兼容多种命名的“重要句子提取”函数 ------------------------------------
def _load_fact_extractor():
    """
    返回一个可调用对象 func(question: str) -> List[str]
    会尝试从 extract_important.py 中加载常见函数名，否则给出兜底实现。
    """
    try:
        import extract_important as ei  # 你的项目文件
    except Exception:
        ei = None

    # 候选函数名（按常见命名）
    candidates = [
        "extract_important_facts",
        "extract_important_sentences",
        "extract_important",
        "get_important_sentences",
        "get_important_facts",
    ]

    if ei is not None:
        for name in candidates:
            fn = getattr(ei, name, None)
            if callable(fn):
                return fn

    # 兜底：若无法导入提取函数，则将整句作为唯一“生成元”
    def _fallback_extract(question: str) -> List[str]:
        if isinstance(question, str) and question.strip():
            return [question.strip()]
        return []
    return _fallback_extract


# ---- 主功能：对一条子问题重新跑完整流程 -----------------------------------
def _run_pipeline_for_question(question: str) -> Tuple[List[Dict], List[str]]:
    """
    对单个“保留子问题”作为新的 question，走你的 betti_pipeline 全流程。
    返回：
      - results: List[dict]  # betti_pipeline 的返回（每条包含 'subq', 'necessary_facts', 'betti0'）
      - retained_subqs: List[str]  # 从 results 提取的最终“✅ 整理出的保留子问题”（即每个 dict 的 'subq'）
    """
    from betti_pipeline import decompose_question_with_betti  # 延迟导入，避免循环
    extract_facts = _load_fact_extractor()

    # 1) 提取重要句子（生成元）
    important_facts = extract_facts(question)
    if not isinstance(important_facts, list):
        important_facts = list(important_facts) if important_facts else []
    important_facts = [s for s in important_facts if isinstance(s, str) and s.strip()]

    # 2) 走 betti_pipeline（它内部会打印各阶段日志）
    results = decompose_question_with_betti(
        question=question,
        important_sentences=important_facts,
    )

    # 3) 收集最终“保留子问题”
    retained = [r.get("subq") for r in (results or []) if isinstance(r, dict) and r.get("subq")]
    return results, retained


def reanalyze_retained_subqs(
    retained_subqs: List[str],
    *,
    verbose: bool = True
) -> List[Dict]:
    """
    对“✅ 整理出的保留子问题”逐条重新分解。
    输入：
      - retained_subqs: List[str]  # 来自你第一轮分析的“✅ 整理出的保留子问题”
    输出：
      - List[Dict]，每个元素对应一次对保留子问题的再分解结果：
        {
          "input_subq": <这次作为问题输入的那条保留子问题>,
          "results": <betti_pipeline 返回的结果列表>,
          "retained_subqs": <这一轮得到的新“✅ 整理出的保留子问题”（从 results['subq'] 提取）>
        }
    """
    outputs: List[Dict] = []
    items = [s for s in (retained_subqs or []) if isinstance(s, str) and s.strip()]

    if verbose:
        print(f"🔁 对 {len(items)} 条“✅ 整理出的保留子问题”逐条重新分解...\n")

    for idx, subq in enumerate(items, 1):
        if verbose:
            print(f"\n====== 重新分解 #{idx} ======")
            print(f"▶ 输入子问题：{subq}\n")

        results, retained = _run_pipeline_for_question(subq)

        outputs.append({
            "input_subq": subq,
            "results": results,
            "retained_subqs": retained
        })

        if verbose:
            print("\n✅ 本轮输出（新的保留子问题）:")
            for s in retained:
                print(f"- {s}")
            print("\n" + "-" * 100)

    return outputs


# ---- 批量接口：主脚本可在成批样本上使用 -----------------------------------
def process_many(
    items: Iterable[Dict],
    *,
    verbose_each: bool = False
) -> List[Dict]:
    """
    对多条样本做“再分解”。每个 item 需包含字段：
      {
        "retained_subqs": List[str],
        ... # 其他字段原样透传
      }
    返回：
      每个 item 新增：
        - "reanalyze_outputs": List[Dict]  # 即 reanalyze_retained_subqs 的输出
    """
    out: List[Dict] = []
    for idx, it in enumerate(items, 1):
        retained = it.get("retained_subqs", []) or []
        if verbose_each:
            print(f"\n==== 批量处理样本 #{idx}（包含 {len(retained)} 条保留子问题） ====")
        re_out = reanalyze_retained_subqs(retained_subqs=retained, verbose=verbose_each)
        new_item = dict(it)
        new_item["reanalyze_outputs"] = re_out
        out.append(new_item)
    return out
