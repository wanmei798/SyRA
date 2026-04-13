# necessary_check.py
from prompts import get_prompt
from backbone import deepseek_inference

# 调试模式开关：True 时打印每个 fact 的 Yes/No 或 概率
DEBUG_NECESSARY = True

def batch_is_fact_necessary(subq, facts):
    """
    原版：返回 [True/False, ...]
    """
    if not facts:
        return []

    facts_str = "\n".join(f"{i+1}. {fact}" for i, fact in enumerate(facts))
    prompt = get_prompt("Necessary_facts", subq=subq, facts_str=facts_str)
    raw_output = deepseek_inference(prompt).strip()

    lines = [line.strip() for line in raw_output.split("\n") if line.strip()]
    results = []
    for line in lines:
        if line == "Yes":
            results.append(True)
        elif line == "No":
            results.append(False)
    while len(results) < len(facts):
        results.append(False)

    if DEBUG_NECESSARY:
        print("\n🔍 必要性判断（无概率）")
        print("Sub-question:", subq)
        for fact, res in zip(facts, results):
            print(f"   [{'Yes' if res else 'No '}] {fact}")
        print()

    return results

def batch_is_fact_necessary_with_probs(subq, facts):
    """
    新版：返回 (flags, probs)
      flags: List[bool]   -> Yes/No
      probs: List[float]  -> 0.0~1.0 置信度
    """
    if not facts:
        return [], []

    facts_str = "\n".join(f"{i+1}. {fact}" for i, fact in enumerate(facts))
    prompt = get_prompt("Necessary_facts_proba", subq=subq, facts_str=facts_str)
    raw = deepseek_inference(prompt).strip()

    lines = [line.strip().lower() for line in raw.split("\n") if line.strip()]
    flags, probs = [], []

    import re
    for line in lines[:len(facts)]:
        is_yes = line.startswith("yes")
        is_no  = line.startswith("no")
        p = None

        m = re.search(r"p\s*=\s*([01](?:\.\d+)?)", line)
        if m:
            try:
                p = float(m.group(1))
            except:
                p = None
        if p is None:
            m2 = re.search(r"\b([01](?:\.\d+)?)\b", line)
            if m2:
                try:
                    p = float(m2.group(1))
                except:
                    p = None
        if p is None:
            p = 0.5

        if is_yes:
            flags.append(True);  probs.append(max(0.0, min(1.0, p)))
        elif is_no:
            flags.append(False); probs.append(max(0.0, min(1.0, p)))
        else:
            flags.append(False); probs.append(0.5)

    while len(flags) < len(facts):
        flags.append(False); probs.append(0.5)

    if DEBUG_NECESSARY:
        print("\n🔍 必要性判断（含概率）")
        print("Sub-question:", subq)
        for fact, f, p in zip(facts, flags, probs):
            print(f"   [{'Yes' if f else 'No '}] p={p:.2f}  {fact}")
        print()

    return flags, probs
