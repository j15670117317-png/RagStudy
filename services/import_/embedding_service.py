import logging
logging.basicConfig(level=logging.INFO)
from typing import Any

from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from config.settings import settings
from process.import_.state import ImportState
embedding_function = BGEM3EmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL,
            device='cpu',
            use_fp16=False,
            normalize_embeddings=True  # 模型原生对稠密+稀疏向量做L2归一化
)
def embedding_chunks(state:ImportState)->ImportState:
    chunks:list[dict[str,Any]] = _validate_data_chunks(state)
    _batch_embed_chunk_vector(chunks)
    state['chunks_with_vector'] = chunks
    return state

def _validate_data_chunks(state:ImportState)->list[dict[str,Any]]:
    chunks = state.get('chunks')

    if not chunks:
        logging.error('No chunks found in state')
        raise ValueError('No chunks found in state')

    return chunks

def _batch_embed_chunk_vector(chunks):
    for i in range(0,len(chunks),5):
        current_batch_data = chunks[i:i+5]

        current_batch_content = [f"{chunk['subject_name']}:{chunk['content']}" for chunk in current_batch_data]

        embedding_list: dict[str, Any] = embedding_function.encode_documents(current_batch_content)

        for index,chunk in enumerate(current_batch_data):
            chunk['dense_vector'] = embedding_list['dense'][index]
            sparse_vector_raw = embedding_list['sparse'][index].tocoo()
            sparse_vector = {int(idx): float(val) for idx, val in zip(sparse_vector_raw.coords[0], sparse_vector_raw.data)}
            chunk['sparse_vector'] = sparse_vector
        logging.info(f"Embedded {len(current_batch_data)} chunks")
