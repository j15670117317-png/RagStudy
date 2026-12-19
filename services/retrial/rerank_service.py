import logging
from typing import Tuple

from langchain_core.output_parsers import StrOutputParser

from config.settings import settings
from model.model_provider import model_provider
from process.retrial.state import QueryState
from utils.load_prompt import load_prompt
from utils.rerank_utils import compute_token_number, compute_rerank_score


def rerank_doc(state:QueryState)->QueryState:
    rewritten_query, fused_result, web_search_result = _validate_rewritten_query_fused_web(state)
    question_answer_pair_local = _create_question_answer_pair(fused_result,rewritten_query)
    scores_local = compute_rerank_score(question_answer_pair_local)
    for score,chunk in zip(scores_local,fused_result):
        chunk['score'] = score
    fused_result.sort(key=lambda x: x['score'], reverse=True)
    final_list = _dynamic_select_top(fused_result)
    state['reranked_docs'] = final_list
    if web_search_result:
        question_answer_pair_web = _create_question_answer_pair(web_search_result,rewritten_query)
        scores_web = compute_rerank_score(question_answer_pair_web)
        for score, chunk in zip(scores_web, web_search_result):
            chunk['score'] = score
        best_web = max(web_search_result,key=lambda x: x['score'])
        if best_web['score'] > 0.7:
            state['reranked_docs'] = final_list + [best_web]
    return state

def _validate_rewritten_query_fused_web(state)->Tuple[str,list,list]:
    rewritten_query = state.get('rewrite_query')
    fused_result = state.get('rrf_fusion_result')
    #web_query_result只用于返回结果，不强制要求
    web_search_result = state.get('web_query_result')

    if not rewritten_query or not fused_result:
        logging.error("Rewritten query, fused result, or web search result is missing")
        raise ValueError("Rewritten query, fused result, or web search result is missing")

    return rewritten_query, fused_result, web_search_result


def _create_question_answer_pair(fused_result, rewritten_query)->list[Tuple[str,str]]:
    question_answer_pair:list[Tuple[str,str]] = []
    query_token_number = compute_token_number(rewritten_query)

    for chunk in fused_result:
        answer = chunk['content']
        answer_token_number = compute_token_number(answer)

        if (query_token_number + answer_token_number) > 512:
            llm = model_provider.llm_model()
            prompt = load_prompt("rerank_answer_compress")

            chain = prompt | llm | StrOutputParser()

            answer = chain.invoke({"question": rewritten_query, "answer": answer, "limit": 512})

        question_answer_pair.append((rewritten_query, answer))

    return question_answer_pair


def _dynamic_select_top(fused_result):
    max_k = settings.MAX_TRUNCATE_LENGTH
    min_k = settings.MIN_TRUNCATE_LENGTH
    truncate_ratio = settings.TRUNCATE_RATIO
    truncate_abs = settings.TRUNCATE_ABS

    max_k = min(max_k, len(fused_result))
    truncate_index = max_k

    if max_k > min_k:
        for index in range(min_k-1, max_k-1):
            cur_score = fused_result[index]['score']
            next_score = fused_result[index+1]['score']
            gap_abs_score = cur_score - next_score
            gap_ratio = gap_abs_score / (fused_result[0].get("score", 0.0) + 1e-7)

            if gap_abs_score > truncate_abs or gap_ratio > truncate_ratio:
                truncate_index = index + 1
                break

    return fused_result[:truncate_index]