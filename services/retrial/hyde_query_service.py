import logging
from typing import Tuple

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser

from config.settings import settings
from model.model_provider import model_provider
from process.retrial.state import QueryState
from utils.embedding_utils import generate_embedding
from utils.load_prompt import load_prompt
from utils.milvus_utils import create_hybrid_search_requests, hybrid_search


def _validate_rewrite_subject(state)->Tuple[str,str]:
    rewrite_query = state.get('rewrite_query')
    subject_names = state.get('subject_names')

    if not rewrite_query:
        logging.error('rewrite_query is required')
        raise ValueError('rewrite_query is required')

    if not subject_names:
        logging.error('subject_name is required')
        raise ValueError('subject_name is required')

    return rewrite_query,subject_names

def _rewrite_generate_hyde(rewrite_query):
    prompt = load_prompt("hyde_rewrite")
    llm = model_provider.llm_model()

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({"rewritten_query": rewrite_query})

    return result

def _search_chunks_by_hyde(rewrite_query, subject_names,hyde_document):
    embeddings =generate_embedding([rewrite_query + " " + hyde_document])
    dense_vector = embeddings['dense'][0]
    sparse_vector = embeddings['sparse'][0]

    reqs = create_hybrid_search_requests(
        dense_vector,
        sparse_vector,
        expr="subject_name in {}".format(subject_names),
        limit=10
    )
    result = hybrid_search(
        collection_name=settings.MILVUS_CHUNK_COLLECTION,
        reqs=reqs,
        rerank_weight=(0.5,0.5),
        norm_score=True,
        limit=5,
        output_fields=[
            'chunk_id','file_title','subject_name','parent_title','title','part','content'
        ]
    )

    return result

def _normalize_result(query_result):

    return [
        {
            'chunk_id':item.get('entity').get('chunk_id'),
            'file_title':item.get('entity').get('file_title'),
            'subject_name':item.get('entity').get('subject_name'),
            'parent_title':item.get('entity').get('parent_title'),
            'title':item.get('entity').get('title'),
            'part':item.get('entity').get('part'),
            'content':item.get('entity').get('content'),
            'score':item.get('distance')
        }for item in query_result[0]
    ]

def hyde_query(state:QueryState)->QueryState:
    rewrite_query,subject_names = _validate_rewrite_subject(state)
    hyde_document = _rewrite_generate_hyde(rewrite_query)
    hyde_result = _search_chunks_by_hyde(rewrite_query,subject_names,hyde_document)
    norm_chunks = _normalize_result(hyde_result)
    state['hyde_query_result'] = norm_chunks
    return state