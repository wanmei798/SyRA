# extract_important.py
import os
import warnings
import torch
from transformers import (
    T5Tokenizer,
    T5EncoderModel,
    T5ForConditionalGeneration,
)
from transformers.utils import logging as hf_logging
from torch.nn import Linear, Module
from nltk.tokenize import sent_tokenize

# ===== 可选：首次运行需下载 punkt =====
# import nltk
# nltk.download('punkt')

# ===== 降噪：关闭大部分库级别的 INFO/WARNING =====
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", category=FutureWarning)

# ===== 二分类模型定义 =====
class T5BinaryClassifier(Module):
    def __init__(self, t5_model_name: str = "t5-small"):
        super().__init__()
        self.t5_encoder = T5EncoderModel.from_pretrained(t5_model_name)
        self.classifier = Linear(self.t5_encoder.config.d_model, 2)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.t5_encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_hidden = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_hidden)

# ===== 设备设置 =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== 路径与模型加载（全局只加载一次）=====
model_path = "E:/src_Math_Reasoning1"
model_ckpt = os.path.join(model_path, "best_model/model.pt")

# 分类模型（统一使用新 tokenizer 行为）
tokenizer_cls = T5Tokenizer.from_pretrained("t5-small", legacy=False)
model_cls = T5BinaryClassifier("t5-small").to(device)

# 更安全的加载方式：优先 weights_only=True，不兼容则回退
try:
    ckpt = torch.load(model_ckpt, map_location=device, weights_only=True)  # PyTorch>=2.2
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model_cls.load_state_dict(state)
except TypeError:
    # 旧版 PyTorch 没有 weights_only 参数
    ckpt = torch.load(model_ckpt, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model_cls.load_state_dict(state)
model_cls.eval()

# 拆句模型（同样使用新 tokenizer 行为）
tokenizer_split = T5Tokenizer.from_pretrained("t5-base", legacy=False)
model_split = T5ForConditionalGeneration.from_pretrained(
    "kikoaumond/t5-base-sentence-splitting4"
).to(device)
model_split.eval()

# ===== 子函数: 分类 =====
def predict_importance(sentence: str) -> str:
    prompt = (
        "Does the following sentence provide essential information or numbers needed to solve the problem? "
        + sentence
    )
    inputs = tokenizer_cls(
        prompt,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=512,
    ).to(device)
    with torch.no_grad():
        logits = model_cls(inputs.input_ids, inputs.attention_mask)
        _, pred = torch.max(logits, dim=1)
    return "Yes" if pred.item() == 1 else "No"

# ===== 子函数: 拆句 =====
def split_complex_sentence(sentence: str):
    prompt = f"split: {sentence}"
    inputs = tokenizer_split(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)
    with torch.no_grad():
        outputs = model_split.generate(
            **inputs,
            max_length=256,
            num_beams=4,
            early_stopping=True,
        )
    decoded = tokenizer_split.decode(outputs[0], skip_special_tokens=True)
    sub_sents = [s.strip() for s in decoded.split("\n") if len(s.strip()) > 5]
    # 去重并保持顺序
    return list(dict.fromkeys(sub_sents))

# ===== ✅ 外部调用接口 =====
def extract_important_sentences(question: str):
    """
    输入问题字符串，返回所有标签为 Yes 的最小生成元子句列表。
    - 对每个原句先做重要性二分类
    - 若是重要且为复合句（包含 and/or），再拆分并逐条复判
    """
    result = []
    sentences = sent_tokenize(question)

    for sent in sentences:
        label = predict_importance(sent)

        # 若是重要句且为复合句，则拆分并逐句判断
        if label == "Yes" and (" and " in sent or " or " in sent):
            try:
                sub_sentences = split_complex_sentence(sent)
                seen = set()
                for sub in sub_sentences:
                    for line in sent_tokenize(sub):
                        line = line.strip()
                        if line and line not in seen:
                            seen.add(line)
                            if predict_importance(line) == "Yes":
                                result.append(line)
            except Exception:
                # 拆句失败时保留原句
                result.append(sent)
        elif label == "Yes":
            result.append(sent)

    return result

# ===== 可选：调试用主函数 =====
if __name__ == "__main__":
    test_question = (
        "Janet’s ducks lay 16 eggs per day. "
        "She eats three for breakfast every morning and bakes muffins for her friends every day with four. "
        "She sells the remainder at the farmers' market daily for $2 per fresh duck egg. "
        "How much in dollars does she make every day at the farmers' market?"
    )
    important = extract_important_sentences(test_question)
    print("\n📌 提取的重要句子（生成元）：")
    for s in important:
        print("-", s)
