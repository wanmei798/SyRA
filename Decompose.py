# Decompose.py —— 薄封装主文件：解析参数 → 调用 trace_tree.DecompositionRunner
# 启用覆盖率 R + ✅ 统一开启审计（根节点三策略修复对所有题目生效）

import argparse
import necessary_check as nec
from trace_tree import DecompositionRunner

DEFAULT_DATA_PATH = "data/gsm8k/gsm8k.jsonl"

# ========= 代码内置开关（无需命令行）=========
FORCE_TRACE_TREE = True
FORCE_TRACE_MERMAID = False

# 覆盖率严格保留（R）
FORCE_STRICT_RETAIN = True
FORCE_RETAIN_THRESHOLD = 1.0
FORCE_STRICT_MODE = "patch"
FORCE_MAX_RETRIES = 1

# 终止策略：R=1 且无新增生成元 → 终止该分支
FORCE_STOP_IF_FULL_COVER_NO_NEW = True

# 数值稳定项
FORCE_EPS = 1e-8

# ✅ 全局开启审计
FORCE_AUDIT = True
FORCE_VERIFY_THRESHOLD = 75.0
FORCE_REFINE_ROUNDS = 1
FORCE_INCLUDE_CHILDREN_IN_CTX = False
# =========================================

def parse_args():
    parser = argparse.ArgumentParser(description="Decompose questions (recursively) with tree output, coverage check (R), and auditing.")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH, help="Path to the GSM8K jsonl file.")
    parser.add_argument("--limit", type=int, default=0, help="Number of questions to process.")
    parser.add_argument("--sim-threshold", type=float, default=0.3)
    parser.add_argument("--debug-necessary", action="store_true", help="Enable debug prints for necessary-facts checking.")
    parser.add_argument("--st-device", type=str, default="", help="Device string for SemanticGuard (e.g., cuda/cpu).")
    parser.add_argument("--drop-against", type=str, choices=["clean", "raw", "both"], default="both")
    parser.add_argument("--max-depth", type=int, default=5, help="递归分解最大层数")
    # 树打印
    parser.add_argument("--trace-tree", action="store_true", help="Print provenance tree (ASCII) after analysis.")
    parser.add_argument("--trace-mermaid", action="store_true", help="Additionally print Mermaid flowchart.")
    # 覆盖率 R 设置
    parser.add_argument("--strict-retain", action="store_true", help="Enable strict coverage check (R==threshold).")
    parser.add_argument("--retain-threshold", type=float, default=1.0, help="Coverage threshold (usually 1.0).")
    parser.add_argument("--strict-mode", type=str, choices=["patch","retry"], default="patch", help="Fix strategy when coverage < threshold.")
    parser.add_argument("--max-retries", type=int, default=1, help="Max retries for 'retry' mode.")
    # 终止策略
    parser.add_argument("--stop-if-full-cover-no-new", action="store_true", help="Stop branch when R==threshold and no new generators.")
    # 数值稳定项
    parser.add_argument("--eps", type=float, default=1e-8, help="Numerical epsilon for stability.")
    # ✅ 审计参数（CLI 保留，但默认由 FORCE_* 覆盖）
    parser.add_argument("--audit", action="store_true", help="Enable auditing (scoring/refine/backprop and root multi-strategy repair).")
    parser.add_argument("--verify-threshold", type=float, default=75.0, help="Score threshold to trigger fixes.")
    parser.add_argument("--refine-rounds", type=int, default=1, help="Refine rounds for low-scored nodes.")
    parser.add_argument("--include-child-ctx", action="store_true", help="Include child answers in scoring context.")
    return parser.parse_args()

def main():
    args = parse_args()

    # 代码内置开关优先
    args.trace_tree = FORCE_TRACE_TREE or args.trace_tree
    args.trace_mermaid = FORCE_TRACE_MERMAID or args.trace_mermaid

    args.strict_retain = FORCE_STRICT_RETAIN or args.strict_retain
    args.retain_threshold = FORCE_RETAIN_THRESHOLD if FORCE_STRICT_RETAIN else args.retain_threshold
    args.strict_mode = FORCE_STRICT_MODE if FORCE_STRICT_RETAIN else args.strict_mode
    args.max_retries = FORCE_MAX_RETRIES if FORCE_STRICT_RETAIN else args.max_retries

    args.stop_if_full_cover_no_new = FORCE_STOP_IF_FULL_COVER_NO_NEW or args.stop_if_full_cover_no_new
    args.eps = FORCE_EPS if FORCE_EPS is not None else args.eps

    # ✅ 全局开启审计 + 阈值等
    args.audit = FORCE_AUDIT or args.audit
    args.verify_threshold = FORCE_VERIFY_THRESHOLD
    args.refine_rounds = FORCE_REFINE_ROUNDS
    args.include_child_ctx = FORCE_INCLUDE_CHILDREN_IN_CTX

    nec.DEBUG_NECESSARY = args.debug_necessary
    print("⚙️  已开启必要性判断调试输出（DEBUG_NECESSARY = True）" if args.debug_necessary
          else "⚙️  必要性判断调试输出关闭（DEBUG_NECESSARY = False）")

    runner = DecompositionRunner(
        trace_tree=None,
        strict_retain_enabled=args.strict_retain,
        retain_threshold=args.retain_threshold,
        strict_mode=args.strict_mode,
        max_retries=args.max_retries,
        stop_if_full_cover_no_new=args.stop_if_full_cover_no_new,
        eps=args.eps
    )
    runner.run_dataset(
        data_path=args.data,
        limit=args.limit,
        sim_threshold=args.sim_threshold,
        st_device=args.st_device,
        drop_against=args.drop_against,
        max_depth=args.max_depth,
        print_ascii=args.trace_tree,
        print_mermaid=args.trace_mermaid,
        # ✅ 对所有题启用审计（触发根节点三策略修复 + 展示）
        audit=args.audit,
        verify_threshold=args.verify_threshold,
        refine_rounds=args.refine_rounds,
        include_child_answers_in_context=args.include_child_ctx,
    )

if __name__ == "__main__":
    main()
