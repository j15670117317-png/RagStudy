import logging
logging.basicConfig(level=logging.INFO)
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from config.settings import settings

_BGE_M3 : BGEM3EmbeddingFunction | None = None

def get_bge_m3()->BGEM3EmbeddingFunction:
    """
    获取BGE-M3嵌入函数
    """
    global _BGE_M3
    if _BGE_M3:
        logging.info('BGE-M3 embedding function already exists')
        return _BGE_M3

    try:
        _BGE_M3 = BGEM3EmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL,
            device='cpu',
            use_fp16=False,
            normalize_embeddings=True  # 模型原生对稠密+稀疏向量做L2归一化
        )
        return _BGE_M3
    except Exception as e:
        logging.error(f'Error creating BGE-M3 embedding function: {e}')
        raise

def generate_embedding(texts:list[str]):
    global _BGE_M3

    if not _BGE_M3:
        _BGE_M3 = get_bge_m3()

    embedding_list = _BGE_M3.encode_documents(texts)

    #稀疏向量是多个文本拼接起来的，所以要逐个文本处理
    process_sparse = []
    for i in range(len(texts)):
        start = embedding_list['sparse'].indptr[i]
        end = embedding_list['sparse'].indptr[i+1]

        sparse_indices = embedding_list['sparse'].indices[start:end].tolist()
        sparse_data = embedding_list['sparse'].data[start:end].tolist()

        sparse_dict=  dict(zip(sparse_indices, sparse_data))

        process_sparse.append(sparse_dict)

    final_result = {
        "dense":[em.tolist() for em in embedding_list['dense']], #稠密向量不需要处理，直接转tolist，方便后面进行json转换
        "sparse":process_sparse
    }

    return final_result
