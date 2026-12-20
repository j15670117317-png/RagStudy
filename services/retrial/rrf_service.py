import logging
from typing import Tuple

from process.retrial.state import QueryState


def _validate_recall_result(state)->Tuple[list, list,list]:
    embedding_result = state.get('embedding_query_result')
    hyde_result = state.get('hyde_query_result')
    title_result = state.get('title_recall_result')
    if not embedding_result:
        logging.error("Embedding result is empty")
    if not hyde_result:
        logging.error("HyDE result is empty")
    if not title_result:
        logging.error("Title result is empty")
    return embedding_result, hyde_result,title_result


def _fuse(data_list,k=60,top=5):
    score_dict:dict[str,float] = {}
    chunk_dict:dict[str,dict] = {}
    for weight,data in data_list:
        for rank,chunk in enumerate(data,start=1):
            rank_score = weight * (1 / (k + rank))
            chunk_id = chunk['chunk_id']
            score_dict[chunk_id] = score_dict.get(chunk_id,0.0) + rank_score
            chunk_dict.setdefault(chunk_id,chunk)

    rrf_chunks = []
    for chunk_id,chunk in chunk_dict.items():
        chunk['score'] = score_dict[chunk_id]
        rrf_chunks.append(chunk)

    rrf_chunks.sort(key=lambda x:x['score'],reverse=True)

    return rrf_chunks[:top]


def fuse_by_rrf(state:QueryState)->QueryState:
    embedding_result, hyde_result,title_result = _validate_recall_result(state)
    result_list:list = _fuse([(1/3,embedding_result), (1/3,hyde_result), (1/3,title_result)])
    state['rrf_fusion_result'] = result_list

    return state
