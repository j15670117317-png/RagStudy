import logging

from pymilvus import MilvusClient, AnnSearchRequest, WeightedRanker

from config.settings import settings

_milvus_client:MilvusClient | None = None


def get_milvus_client():
    global _milvus_client

    if _milvus_client:
        return _milvus_client

    try:
        _milvus_client = MilvusClient(uri=settings.MILVUS_URL)
        return _milvus_client
    except Exception as e:
        logging.error(f'Failed to connect Milvus:{e}')
        raise

def create_hybrid_search_requests(dense_vector,sparse_vector,expr=None,dense_params = None,sparse_params = None,limit=5):

    if not dense_params:
        dense_params = {"metric_type": 'COSINE'}
    if not sparse_params:
        sparse_params = {"metric_type": 'IP'}

    search_param_1 = {
        "data": [dense_vector],
        "anns_field": "dense_vector",
        "param": dense_params,
        "limit": limit,
        'expr':expr
    }
    request_1 = AnnSearchRequest(**search_param_1)


    search_param_2 = {
        "data": [sparse_vector],
        "anns_field": "sparse_vector",
        "param":sparse_params,
        "limit": limit,
        'expr': expr
    }
    request_2 = AnnSearchRequest(**search_param_2)

    return [request_1,request_2]

def hybrid_search(collection_name,reqs,rerank_weight=(0.5,0.5),norm_score=False,limit=5,output_fields=None,search_params=None):

    global _milvus_client

    if not _milvus_client:
        _milvus_client = get_milvus_client()

    if not output_fields:
        output_fields = ["subject_name"]
    reranker = WeightedRanker(rerank_weight[0],rerank_weight[1],norm_score=norm_score)
    res = _milvus_client.hybrid_search(
        collection_name=collection_name,
        reqs=reqs,
        ranker=reranker,
        limit=limit,
        output_fields=output_fields,
        search_params=search_params
    )

    return res

