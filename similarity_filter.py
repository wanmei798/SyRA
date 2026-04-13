# similarity_filter.py
from typing import List
from sentence_transformers import util

def prune_subqs_similar_to_Q(question: str, sub_questions: List[str], model, sim_thresh: float = 0.85) -> List[str]:
    if not sub_questions:
        return []
    q_emb = model.encode(question, convert_to_tensor=True)
    sq_embs = model.encode(sub_questions, convert_to_tensor=True)
    sims = util.cos_sim(q_emb, sq_embs)[0]
    return [sq for sq, s in zip(sub_questions, sims) if s.item() < sim_thresh]
