import logging
from pathlib import Path

from services.import_.document_split_service import _backup_chunks

logging.basicConfig(level=logging.INFO)
from typing import Any, Tuple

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
    chunks,md_path_obj = _validate_data_chunks(state)
    _batch_embed_chunk_vector(chunks)
    chunks_save_path = md_path_obj.parent / 'chunks_with_vector.json'
    _backup_chunks(chunks, chunks_save_path)
    state['chunks_with_vector'] = chunks
    return state

def _validate_data_chunks(state:ImportState)->Tuple[list[dict[str,Any]],Path]:
    chunks = state.get('chunks')
    md_path = state.get('md_path')
    if not chunks:
        logging.error('No chunks found in state')
        raise ValueError('No chunks found in state')
    if not md_path:
        logging.error('md_path is missing')
        raise ValueError('md_path is missing')

    md_path_obj = Path(md_path)
    if not md_path_obj.is_file():
        logging.error('md_path is not a file, please check the path')
        raise ValueError('md_path is not a file, please check the path')
    return chunks,md_path_obj

def _batch_embed_chunk_vector(chunks):
    for i in range(0,len(chunks),5):
        current_batch_data = chunks[i:i+5]

        current_batch_content = [f"{chunk['subject_name']}:{chunk['content']}" for chunk in current_batch_data]

        embedding_list: dict[str, Any] = embedding_function.encode_documents(current_batch_content)

        for index,chunk in enumerate(current_batch_data):
            chunk['dense_vector'] = embedding_list['dense'][index].tolist()
            sparse_vector_raw = embedding_list['sparse'][index].tocoo()
            sparse_vector = {int(idx): float(val) for idx, val in zip(sparse_vector_raw.coords[0], sparse_vector_raw.data)}
            chunk['sparse_vector'] = sparse_vector
        logging.info(f"Embedded {len(current_batch_data)} chunks")
