# -*- coding: utf-8 -*-
"""
betti_pipeline.py

一层子问题分解流程，带必要性标注和 Betti₀ 计算。

核心变化（重要）：
- Betti₀ 的定义修正为：该子问题需要的必要事实数量（Yes 的数量）。
  * 如果只有 1 个必要事实就能回答（只有一个 Yes）→ Betti₀ = 1（原子）
  * 如果需要多条事实联合才能回答（多个 Yes）→ Betti₀ = #Yes（>1，要继续分解）
  * 如果 0 个 Yes（极少数情况，判定器漏标）→ 防御性设为 Betti₀ = 1

- 打印和返回的 betti0 使用上述新定义，而不是旧的 group 统计。

- 返回给上层的结构是：
  {
      "subq": <子问题文本>,
      "necessary_facts": [仅包含 Yes 的事实串列表],
      "necessity_detail": [(fact_sentence, True/False), ...],
      "betti0": <int>
  }

依赖：
- get_prompt / deepseek_inference: 你的 LLM 调用层
- batch_is_fact_necessary: 判断一条事实是否为解这个子问题所必需 (True/False)
- safe_parse_json_list: 稳健把 LLM 输出解析成字符串列表
"""

from typing import List, Optional, Literal, Sequence, Tuple, Dict, Any
import re
import itertools

from prompts import get_prompt
from backbone import deepseek_inference
from necessary_check import batch_is_fact_necessary
from json_utils import safe_parse_json_list


# ============================================================
# 0. 小工具：通用文本/集合操作
# ============================================================

def _norm(t: str) -> str:
    t = (t or "").strip().lower()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[.?!]+$", "", t)
    return t


def _tokset(s: str) -> set:
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff\s]", " ", (s or "").lower())
    s = re.sub(r"\s+", " ", s).strip()
    return set(s.split()) if s else set()


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ============================================================
# 1. 解析 LLM 输出为 JSON 列表（带修复）
# ============================================================

def _parse_json_list_or_repair(raw: str) -> List[str]:
    """
    稳健解析：
    - 空输出 → []
    - 先尝试 safe_parse_json_list(raw, soft_fail=True)
    - 不行就让 LLM 重写成干净的 JSON 列表
    """
    if raw is None or not str(raw).strip():
        return []

    # 第一次尝试
    try:
        parsed = safe_parse_json_list(raw, soft_fail=True)  # 新版支持 soft_fail
        if isinstance(parsed, list) and parsed:
            return [s for s in parsed if isinstance(s, str) and s.strip()]
    except TypeError:
        # 老版 safe_parse_json_list 没 soft_fail 参数
        try:
            parsed = safe_parse_json_list(raw)
            if isinstance(parsed, list):
                return [s for s in parsed if isinstance(s, str) and s.strip()]
        except Exception:
            pass
    except Exception:
        pass

    # 如果还拿不到：调用 LLM 要求它重写为合法 JSON 字符串数组
    repaired = deepseek_inference(
        "Rewrite the following content as a VALID JSON list of strings ONLY, "
        "no code fences, no headings:\n\n" + str(raw),
        expect_json_list=True
    )
    if repaired is None or not str(repaired).strip():
        return []

    try:
        parsed2 = safe_parse_json_list(repaired, soft_fail=True)
        if isinstance(parsed2, list):
            return [s for s in parsed2 if isinstance(s, str) and s.strip()]
    except TypeError:
        try:
            parsed2 = safe_parse_json_list(repaired)
            if isinstance(parsed2, list):
                return [s for s in parsed2 if isinstance(s, str) and s.strip()]
        except Exception:
            return []
    except Exception:
        return []

    return []


# ============================================================
# 2. 生成子问题（两路）
# ============================================================

def _gen_subqs_from_question(question: str, important_facts: List[str]) -> tuple[str, List[str]]:
    """
    使用原始问题（+事实背景描述）让 LLM 直接拆分成若干子问题。

    返回:
    - raw: LLM 原始输出
    - parsed: 解析好的字符串列表
    """
    head = get_prompt("Decompose_head")
    instruction = get_prompt("Decompose_instruction", important_facts=important_facts)
    prompt = head + f"Q: {question}\n" + instruction

    raw = deepseek_inference(prompt, expect_json_list=True)
    parsed = _parse_json_list_or_repair(raw)
    return raw, parsed


def _gen_subqs_from_facts(question: str, important_facts: List[str]) -> List[str]:
    """
    针对每条重要事实（生成元）单独出题，保持原题背景。
    """
    if not important_facts:
        return []
    prompt = get_prompt(
        "Fact_to_atomic_subqs_ctx",
        question=question,
        important_facts=important_facts
    )
    raw = deepseek_inference(prompt, expect_json_list=True)
    return _parse_json_list_or_repair(raw)


# ============================================================
# 3. LLM 极简过滤（“最多删 1 条” 与目标问句等价的问题）
# ============================================================

def _llm_filter_by_targets_minimal(
    subqs: Sequence[str],
    targets: Sequence[str]
) -> List[str]:
    """
    目标：从 subqs 中“至多删除 1 条”与 targets 中任意问句语义等价/同义的候选。
    其他保持原样顺序，不改写文本，不新增。

    兜底：
    - 如果模型试图删超过 1 条，我们只允许删 1 条，优先删最像目标的那条。
    - 如果模型给空列表，我们只接受这种情况：至少有一条是与目标完全等价（_norm 完全相同）。
      否则回退成“没删”。
    """
    subqs = [s for s in subqs if isinstance(s, str) and s.strip()]
    targets = [t for t in (targets or []) if isinstance(t, str) and t.strip()]
    if not targets or not subqs:
        return list(subqs)

    # 构造提示词：保持你原有的约束格式
    try:
        prompt = get_prompt("SubQ_equiv_filter_minimal_dual", targets=targets, subqs=subqs)
    except Exception:
        # 兼容没有该 prompt 的情况
        t_lines = "\n".join(f"- {t}" for t in targets)
        s_lines = "\n".join(f"- {s}" for s in subqs)
        prompt = f"""You are given up to TWO TARGET QUESTIONS and a list of CANDIDATE SUB-QUESTIONS.

GOAL:
Remove at most one candidate that is semantically equivalent to, or a trivial paraphrase of,
ANY of the TARGET QUESTIONS (i.e., it asks the same quantity). Keep all other candidates unchanged
and in the same order.

INPUT
TARGETS:
{t_lines}

CANDIDATES (one per line, DO NOT rewrite them):
{s_lines}

OUTPUT FORMAT (STRICT):
Return ONLY a valid JSON list of strings that is a subset of the candidates, in the same order.
Do not add new items. Do not edit any text.
If none should be removed, return the original list exactly.
If ALL candidates are equivalent to the TARGETS, return [].
"""

    raw = deepseek_inference(prompt, expect_json_list=True)

    # 解析
    try:
        model_out = safe_parse_json_list(raw, soft_fail=True) if raw and str(raw).strip() else []
    except TypeError:
        try:
            model_out = safe_parse_json_list(raw) if raw and str(raw).strip() else []
        except Exception:
            model_out = []
    except Exception:
        model_out = []

    # 保证输出子集，不改变顺序
    wanted = set(s.strip() for s in model_out if isinstance(s, str))
    kept = [s for s in subqs if s in wanted]
    removed_count = len(subqs) - len(kept)

    # 兜底 + “至多 1 条”限制
    norm_targets = [_norm(t) for t in targets]
    target_norm_set = set(norm_targets)
    exact_matched = [s for s in subqs if _norm(s) in target_norm_set]

    if not kept:
        # 空列表只有在确实有 exact match 的前提下才允许
        if exact_matched:
            return [s for s in subqs if _norm(s) not in target_norm_set]
        return list(subqs)

    if removed_count > 1:
        # 如果删了超过 1 条，缩减为删 1 条
        cand_removed = [s for s in subqs if s not in kept]

        # 优先删和目标规范化完全一致的
        for s in cand_removed:
            if _norm(s) in target_norm_set:
                return [x for x in subqs if x != s]

        # 否则用 jaccard 评分删最像的
        def _score(s: str) -> float:
            ts = _tokset(s)
            return max(_jaccard(ts, _tokset(t)) for t in targets)

        best = max(cand_removed, key=_score)
        return [x for x in subqs if x != best]

    # 正常：删 0 或 1 条
    return kept


# ============================================================
# 4. 合并两路子问题并做轻量去重
# ============================================================

def _merge_subqs(
    subqs_from_facts: List[str],
    subqs_from_q: List[str],
    priority: Literal["facts_first", "question_first", "interleave"] = "facts_first",
    interleave_block: int = 1,
    fuzzy_threshold: float = 0.92
) -> List[str]:
    """
    把“逐生成元子问题”和“整题拆分子问题”合并成一个列表，并进行近似去重。
    fuzzy_threshold 控制相似度（Jaccard on token sets）。
    """
    def _normalize(s: str) -> str:
        s = s.strip().lower()
        s = re.sub(r"\s+", " ", s)
        s = re.sub(r"[ \t]+([?.!,，。！？])$", r"\1", s)
        return s

    def _token_set(s: str) -> set:
        s = re.sub(r"[^a-z0-9\u4e00-\u9fff\s]", " ", s.lower())
        s = re.sub(r"\s+", " ", s).strip()
        return set(s.split()) if s else set()

    a = [s.strip() for s in subqs_from_facts if isinstance(s, str) and s.strip()]
    b = [s.strip() for s in subqs_from_q    if isinstance(s, str) and s.strip()]

    if priority == "facts_first":
        order = a + b
    elif priority == "question_first":
        order = b + a
    else:
        # 交错
        order = []
        it_a = iter(a)
        it_b = iter(b)
        while True:
            ca = list(itertools.islice(it_a, interleave_block))
            cb = list(itertools.islice(it_b, interleave_block))
            if not ca and not cb:
                break
            order.extend(ca)
            order.extend(cb)

    merged: List[str] = []
    seen_norm = set()
    seen_token_sets = []

    for s in order:
        n = _normalize(s)
        if n in seen_norm:
            continue

        ts = _token_set(s)
        dup = any(
            (len(ts & p) / len(ts | p) if (ts | p) else 0.0) >= fuzzy_threshold
            for p in seen_token_sets
        )
        if dup:
            continue

        merged.append(s)
        seen_norm.add(n)
        seen_token_sets.append(ts)

    return merged


# ============================================================
# 5. 属于关系筛选 (S_i ⊂ S_j → 删 i；S_i == S_j → 先到者优先)
# ============================================================

def _subset_filter_via_facts(
    merged_subqs: List[str],
    important_sentences: List[str],
) -> Tuple[List[str], List[frozenset]]:
    """
    对 merged_subqs 里的每个子问题，算出它依赖哪些事实 (necessary=True)，
    得到集合 S_i（用 fact 索引来表示）。
    然后：
        - 如果 S_i 是 S_j 的真子集，就删掉 i（i 被 j 覆盖了）
        - 如果 S_i == S_j，只保留先出现的那个
    返回：
    - refined_subqs: 经过过滤后保留的子问题列表
    - fact_sets_kept: 每个保留子问题对应的必要事实索引集合
    """
    # 先给所有子问题打必要性标记
    all_fact_sets: List[frozenset] = []
    for sq in merged_subqs:
        flags = batch_is_fact_necessary(sq, important_sentences)  # [True/False,...]
        idx_set = frozenset(i for i, keep in enumerate(flags) if keep)
        all_fact_sets.append(idx_set)

    keep_mask = [True] * len(merged_subqs)

    for i in range(len(merged_subqs)):
        if not keep_mask[i]:
            continue
        Si = all_fact_sets[i]
        for j in range(len(merged_subqs)):
            if i == j or not keep_mask[j]:
                continue
            Sj = all_fact_sets[j]
            # i 被 j 覆盖（i 的事实集合是 j 的真子集）→ 删 i
            if Si < Sj:
                keep_mask[i] = False
                break
            # 完全相同集合 → 只留先出现（即较小的 j）
            if Si == Sj and i > j:
                keep_mask[i] = False
                break

    refined = [sq for sq, k in zip(merged_subqs, keep_mask) if k]
    kept_sets = [S for S, k in zip(all_fact_sets, keep_mask) if k]
    return refined, kept_sets


# ============================================================
# 6. 必要性标注 + Betti₀ 计算
# ============================================================

def _build_necessity_annotation(
    subq: str,
    important_sentences: List[str],
) -> Tuple[List[Tuple[str, bool]], List[str], int]:
    """
    对一个子问题：
    - 调用 batch_is_fact_necessary(subq, important_sentences)
      得到每一条事实是否是这个子问题的必要事实 (True = Yes)
    - necessity_detail: [(fact_sentence, True/False), ...]
    - necessary_facts:  [fact_sentence,...] (仅 True 的)
    - betti0_val:       必要事实(Yes) 的数量，至少为 1

    这就是我们新的 Betti₀ 定义。
    """
    flags = batch_is_fact_necessary(subq, important_sentences)
    necessity_detail: List[Tuple[str, bool]] = []
    necessary_facts: List[str] = []
    yes_count = 0

    for fact, keep_flag in zip(important_sentences, flags):
        keep_bool = bool(keep_flag)
        necessity_detail.append((fact, keep_bool))
        if keep_bool:
            yes_count += 1
            necessary_facts.append(fact)

    if yes_count <= 0:
        yes_count = 1  # 防御性下限

    betti0_val = yes_count
    return necessity_detail, necessary_facts, betti0_val


# ============================================================
# 7. 主入口
# ============================================================

def decompose_question_with_betti(
    question: str,
    important_sentences: List[str],
    model: Optional[object] = None,
    sim_threshold: float = 0.3,
    # 以下参数保留接口兼容
    q_sim_threshold: float = 0.74,
    intra_sim_threshold: float = 0.90,
    fact_sim_threshold: float = 0.55,
    st_device: Optional[str] = None,
    merge_priority: Literal["facts_first", "question_first", "interleave"] = "facts_first",
    interleave_block: int = 1,
    fuzzy_threshold: float = 0.92,
    clean_question_for_filter: Optional[str] = None,
    raw_question_for_filter: Optional[str] = None,
    q_filter_mode: Literal["llm"] = "llm",
    drop_against: Literal["clean", "raw", "both"] = "both",
    debug_level_prefix: str = "",
) -> List[Dict[str, Any]]:
    """
    整个一层分解流程：
    1. 从原题生成子问题
    2. 从事实生成子问题
    3. LLM 过滤（至多删除 1 条等价于主问句的子问题）
    4. 合并+去重
    5. 属于关系筛除（S_i ⊂ S_j）
    6. 对保留的子问题做必要性标注，计算 Betti₀=Yes数量
    7. 打印 & 返回结构化结果
    """

    # ---------- Step1: 原题分解 ----------
    subqs_from_q_raw, subqs_from_q = _gen_subqs_from_question(question, important_sentences)
    print(f"📝 原题分解子问题(没有解析): {subqs_from_q_raw}")

    # ---------- Step1.1: LLM 极简过滤（最多删1条、等价于原题问法） ----------
    targets: List[str] = []
    if drop_against in ("clean", "both") and clean_question_for_filter:
        targets.append(clean_question_for_filter)
    if drop_against in ("raw", "both") and raw_question_for_filter:
        # 避免重复同一句
        if not targets or _norm(targets[0]) != _norm(raw_question_for_filter):
            targets.append(raw_question_for_filter)
    if targets:
        subqs_from_q = _llm_filter_by_targets_minimal(subqs_from_q, targets)

    print(f"📝 原题分解子问题(已解析): {subqs_from_q}")

    # ---------- Step2: 逐生成元出题 ----------
    subqs_from_facts = _gen_subqs_from_facts(question, important_sentences)
    print(f"📝 逐生成元出题(已解析): {subqs_from_facts}")

    # ---------- Step3: 合并+近似去重 ----------
    merged = _merge_subqs(
        subqs_from_facts=subqs_from_facts,
        subqs_from_q=subqs_from_q,
        priority=merge_priority,
        interleave_block=interleave_block,
        fuzzy_threshold=fuzzy_threshold
    )
    print(f"🧩 合并后(字符串/近似去重): {merged}")

    if not merged:
        print("（合并后无子问题）")
        return []

    # ---------- Step4: 属于关系（S_i ⊂ S_j）过滤 ----------
    refined, fact_sets_kept = _subset_filter_via_facts(
        merged_subqs=merged,
        important_sentences=important_sentences,
    )

    # 打印属于关系映射
    print("🧮 子问题→生成元 使用关系（索引从 1 起算）:")
    # fact_sets_kept 只覆盖 refined 子问题。我们也想把 merged 的信息展示一下，方便debug。
    # 我们重算一遍 all_fact_sets 和 keep_mask 来做可读输出:
    all_fact_sets_debug: List[frozenset] = []
    for sq in merged:
        flags_dbg = batch_is_fact_necessary(sq, important_sentences)
        idx_set_dbg = frozenset(i for i, keep in enumerate(flags_dbg) if keep)
        all_fact_sets_debug.append(idx_set_dbg)

    # 重新跑一遍 keep_mask 的逻辑，只为了打印对齐：
    keep_mask_debug = [True] * len(merged)
    for i in range(len(merged)):
        if not keep_mask_debug[i]:
            continue
        Si = all_fact_sets_debug[i]
        for j in range(len(merged)):
            if i == j or not keep_mask_debug[j]:
                continue
            Sj = all_fact_sets_debug[j]
            if Si < Sj:
                keep_mask_debug[i] = False
                break
            if Si == Sj and i > j:
                keep_mask_debug[i] = False
                break

    for idx, (sq, S, k) in enumerate(zip(merged, all_fact_sets_debug, keep_mask_debug), 1):
        marks = ", ".join(str(i + 1) for i in sorted(S)) if S else "-"
        tag = "✅保留" if k else "✂️删除"
        print(f"   {idx:02d}. {tag} | 使用生成元: {{{marks}}} | {sq}")

    print("\n✅ 整理出的保留子问题:")
    for q in refined:
        print(f"- {q}")

    print(f"\n🛡️ 语义守卫后子问题(属于关系): {refined}")

    # ---------- Step5: 必要性 & Betti₀ 计算 ----------
    results: List[Dict[str, Any]] = []
    print("")  # 换行美观

    for idx, subq in enumerate(refined, start=1):
        print(f"▶ 子问题 {idx}: {subq}")
        print("   ── 细节（必要性判断）──")

        necessity_detail, necessary_facts, betti0_val = _build_necessity_annotation(
            subq=subq,
            important_sentences=important_sentences,
        )

        # 打印必要性判断
        if important_sentences:
            for (fact_sent, need_flag) in necessity_detail:
                tag = "Yes" if need_flag else "No "
                print(f"      [{tag}] {fact_sent}")
        else:
            print("      (无生成元)")

        # 存结果
        results.append({
            "subq": subq,
            "necessary_facts": necessary_facts,
            "necessity_detail": necessity_detail,
            "betti0": betti0_val,
        })

    # ---------- Step6: 打印 Betti₀ 统计（使用新的定义！） ----------
    print("\n📊 Betti₀ 统计:")
    for r in results:
        print(f"- 子问题: {r['subq']}")
        print(f"  Betti₀: {r['betti0']}  |  necessary_facts: {r['necessary_facts']}")

    # ---------- Step7: 返回结构化结果 ----------
    return results
