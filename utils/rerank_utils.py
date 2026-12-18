from typing import Tuple

from FlagEmbedding import FlagReranker

from config.settings import settings

_RERANK_MODEL:FlagReranker | None = None


def get_rerank_model():
    global _RERANK_MODEL

    if _RERANK_MODEL is None:
        _RERANK_MODEL = FlagReranker(
            model_name_or_path=settings.RERANK_MODEL,
            devices=settings.RERANK_MODEL_DEVICES,
            use_fp16=settings.RERANK_MODEL_USE_FP16
        )

        return _RERANK_MODEL

    return _RERANK_MODEL

def compute_rerank_score(question_answer_pair:list[Tuple[str,str]]):
    rerank_model = get_rerank_model()
    scores = rerank_model.compute_score(question_answer_pair)
    return scores

def compute_token_number(text):
    rerank_model = get_rerank_model()
    tokenizer = rerank_model.tokenizer
    tokenized_list = tokenizer.encode(text,add_special_tokens=False)
    return len(tokenized_list)
