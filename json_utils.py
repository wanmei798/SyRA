# -*- coding: utf-8 -*-
"""
json_utils.py
鲁棒解析 LLM 返回的“JSON 列表”文本，容错常见脏格式：
- Markdown 代码围栏 ``` 或 ```json
- 单引号列表 ['a', 'b']
- 智慧引号
- 尾逗号、缺右引号、缺少 ] 的轻度修复
- 顶层非 list 时的按行降级切分
如果仍解析失败，可选择抛错或返回 [] 软失败。
"""
from __future__ import annotations
import json
import re
import ast
from typing import List, Any, Optional

# ===== 调试配置（可按需开启） =====
DEBUG_JSON_DUMP = False
DEBUG_JSON_PATH = "/mnt/data/last_llm_json_dump.txt"

def _debug_dump(raw: Any) -> None:
    if not DEBUG_JSON_DUMP:
        return
    try:
        with open(DEBUG_JSON_PATH, "w", encoding="utf-8") as f:
            f.write(str(raw))
    except Exception:
        pass

# ===== 内部工具函数 =====
_CODE_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9]*\s*([\s\S]*?)\s*```\s*$")

def _strip_code_fences(text: str) -> str:
    """去掉 Markdown 代码围栏 ```json ... ``` / ``` ... ```"""
    m = _CODE_FENCE_RE.match(text.strip())
    return m.group(1) if m else text

def _normalize_quotes(text: str) -> str:
    """统一引号：智慧引号 -> 普通引号"""
    return (text
            .replace("“", "\"").replace("”", "\"")
            .replace("‘", "'").replace("’", "'"))

def _strip_non_json_wrappers(text: str) -> str:
    """去掉常见提示符、标签、前后缀噪声（如 'JSON:'、'List:'）"""
    t = text.strip()
    t = re.sub(r"^\s*(json|list|array)\s*:\s*", "", t, flags=re.I)
    return t

def _attempt_json(text: str) -> Any:
    return json.loads(text)

def _attempt_json_like_with_ast(text: str) -> Any:
    """
    当 JSON 失败时，尝试把单引号/尾逗号的 Python list 形式用 ast.literal_eval 解析。
    仅用于顶层是 list 的情况。
    """
    val = ast.literal_eval(text)
    if not isinstance(val, list):
        raise ValueError("Top-level is not list")
    return val

def _balance_quotes_in_list_literal(text: str) -> str:
    """
    针对常见错误：最后一个元素缺少右引号/结尾方括号配对问题。
    粗粒度修复：如果双引号数量为奇数，尝试在结尾方括号前补一个；缺失 ] 也补齐。
    """
    t = text.strip()
    if t.count("[") > t.count("]"):
        t = t + "]"
    if t.count("\"") % 2 == 1:
        idx = t.rfind("]")
        if idx != -1:
            t = t[:idx] + "\"" + t[idx:]
    return t

def _coerce_to_str_list(val: Any) -> List[str]:
    """把解析后的值规整为 str 列表（非 str 的用 str() 转换）"""
    if isinstance(val, list):
        out = []
        for x in val:
            if isinstance(x, str):
                s = x.strip()
                if s:
                    out.append(s)
            else:
                s = str(x).strip()
                if s:
                    out.append(s)
        return out

    # 有些模型会输出用换行分隔的“列表”
    if isinstance(val, str):
        cand = [s.strip("-•* \t") for s in val.splitlines() if s.strip()]
        if len(cand) >= 2:
            return cand
        return [val.strip()] if val.strip() else []

    # 兜底
    s = str(val).strip()
    return [s] if s else []

# ===== 对外主函数 =====
def safe_parse_json_list(raw_output: Optional[str], soft_fail: bool = False) -> List[str]:
    """
    鲁棒解析：尽力把模型返回解析为字符串列表。
    支持：
      - Markdown 代码围栏 ``` / ```json
      - 单引号列表 ['a', 'b']
      - 智慧引号
      - 尾逗号、缺右引号、缺 ] 的轻度修复
      - 顶层不是 list 时，尝试按行切分为列表
    参数：
      raw_output: 原始字符串
      soft_fail : True 时，解析失败返回 [] 而不是抛错
    返回：
      list[str]
    失败：
      soft_fail=False 时抛 ValueError；soft_fail=True 时返回 []
    """
    if raw_output is None:
        return []

    _debug_dump(raw_output)

    # 预清洗
    text = str(raw_output)
    text = _strip_code_fences(text)
    text = _strip_non_json_wrappers(text)
    text = _normalize_quotes(text)

    # 1) 直接 JSON
    try:
        val = _attempt_json(text)
        return _coerce_to_str_list(val)
    except Exception:
        pass

    # 2) “看起来像 list”，尝试修复并重试
    looks_like_list = "[" in text and ("]" in text or "['" in text or '["' in text)
    if looks_like_list:
        # 去掉常见尾逗号
        text2 = re.sub(r",\s*\]", "]", text)
        # 尝试补齐引号/方括号
        text2 = _balance_quotes_in_list_literal(text2)
        # 2.1 JSON 再试
        try:
            val = _attempt_json(text2)
            return _coerce_to_str_list(val)
        except Exception:
            # 2.2 ast 再试（兼容单引号）
            try:
                val = _attempt_json_like_with_ast(text2)
                return _coerce_to_str_list(val)
            except Exception:
                pass

    # 3) 从文本中提取第一段 [ ... ] 片段再试
    m = re.search(r"\[.*\]", text, flags=re.S)
    if m:
        frag = _balance_quotes_in_list_literal(m.group(0))
        try:
            val = _attempt_json(frag)
            return _coerce_to_str_list(val)
        except Exception:
            try:
                val = _attempt_json_like_with_ast(frag)
                return _coerce_to_str_list(val)
            except Exception:
                pass

    # 4) 退化：按行/分号分割
    lines = [s.strip("-•* \t") for s in re.split(r"[\r\n;]+", text) if s.strip()]
    if len(lines) >= 2:
        return lines

    # 5) 仍无法解析
    if soft_fail:
        return []
    raise ValueError(f"无法从输出中解析 JSON 列表（已尝试容错）：{repr(raw_output)[:500]}")
