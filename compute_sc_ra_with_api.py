"""
compute_sc_ra_with_api.py
批量计算 SyRA 输出文件的 Source-Consistency (SC) 和 Reasoning-Alignment (RA)。

使用：
    python compute_sc_ra_with_api.py

说明：
- 自动读取 result/gsm8k 目录下的所有 .txt 文件；
- 调用 backbone.deepseek_inference()；
- 输出结果到 sc_ra_results.csv。
"""

import os
import re
import pandas as pd
from tqdm import tqdm
from backbone import deepseek_inference


# =================== Step 1: 解析 txt 文件 ===================
def parse_tree_file(file_path: str):
    """解析单个 SyRA 树形文件，提取原始问题、推理文本和答案"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        # 提取根问题 Q0
        q0_match = re.search(r"Q0:\s*(.*)", text)
        # 提取推理部分
        reasoning_match = re.search(r"root initial reasoning：([\s\S]*?)三种解题思路", text)
        # 提取最终答案
        ans_match = re.search(r"↳\s*答案：([0-9A-Za-z\.\-]+)", text)

        q0 = q0_match.group(1).strip() if q0_match else ""
        reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
        ans = ans_match.group(1).strip() if ans_match else ""

        return {"question": q0, "reasoning": reasoning, "answer": ans}
    except Exception as e:
        print(f"[ERROR] Failed to parse {file_path}: {e}")
        return {"question": "", "reasoning": "", "answer": ""}


# =================== Step 2: 调用大模型计算指标 ===================
def compute_sc_ra(q, reasoning, ans):
    """调用 API 计算 SC / RA，返回两个浮点数"""
    if not q or not reasoning:
        return 0.0, 0.0

    # Source-Consistency
    sc_prompt = f"""
You are evaluating the logical consistency of reasoning with respect to the question.

Question:
{q}

Reasoning steps:
{reasoning}

Rate from 0 to 1 how logically consistent the reasoning is with the question
(1 = completely consistent, 0 = contradictory or irrelevant).
Return only a number.
"""
    sc_resp = deepseek_inference(sc_prompt, temperature=0.0, max_tokens=20)
    try:
        sc = float(re.findall(r"[0-1]\.\d+|[0-1]", sc_resp)[0])
    except:
        sc = 0.0

    # Reasoning-Alignment
    ra_prompt = f"""
You are evaluating how well the reasoning supports the final answer.

Question:
{q}

Reasoning:
{reasoning}

Final Answer: {ans}

Rate from 0 to 1 how strongly the reasoning supports the given answer
(1 = fully supports and logically correct, 0 = does not support or contradicts).
Return only a number.
"""
    ra_resp = deepseek_inference(ra_prompt, temperature=0.0, max_tokens=20)
    try:
        ra = float(re.findall(r"[0-1]\.\d+|[0-1]", ra_resp)[0])
    except:
        ra = 0.0

    return sc, ra


# =================== Step 3: 主程序 ===================
def main():
    input_dir = "result/gsm8k"   # ✅ 你的数据目录
    output_csv = "sc_ra_results.csv"

    if not os.path.exists(input_dir):
        print(f"[ERROR] Directory not found: {input_dir}")
        return

    results = []
    files = [f for f in os.listdir(input_dir) if f.endswith(".txt")]
    print(f"[INFO] Found {len(files)} files in {input_dir}")

    for fname in tqdm(files, desc="Processing tree files"):
        fpath = os.path.join(input_dir, fname)
        parsed = parse_tree_file(fpath)

        if not parsed["question"] or not parsed["reasoning"]:
            results.append([fname, 0.0, 0.0, 0])
            continue

        sc, ra = compute_sc_ra(parsed["question"], parsed["reasoning"], parsed["answer"])
        results.append([fname, sc, ra, 1])

    # 保存结果
    df = pd.DataFrame(results, columns=["filename", "SC", "RA", "parsed_ok"])
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"\n✅ All done! Results saved to: {output_csv}")
    print(df.head())


if __name__ == "__main__":
    main()