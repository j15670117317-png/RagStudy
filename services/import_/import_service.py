import logging

from pymilvus import MilvusClient, DataType
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from config.settings import settings
from process.import_.state import ImportState
from utils.milvus_utils import get_milvus_client

embedding_function = BGEM3EmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL,
            device='cpu',
            use_fp16=False,
            normalize_embeddings=True  # 模型原生对稠密+稀疏向量做L2归一化
)
def ingestion(state:ImportState)->ImportState:
    chunks = _validate_data_chunks(state)
    _prepare_subject_name_milvus_collection()
    _insert_into_milvus(chunks)
    state['chunks'] = chunks
    return state

def _validate_data_chunks(state:ImportState)->list:
    chunks = state.get('chunks_with_vector')
    if not chunks:
        logging.error('No chunks with vector found in state')
        raise ValueError('No chunks with vector found in state')

    return chunks


def _prepare_subject_name_milvus_collection():
    milvus_client = get_milvus_client()
    has_chunks_collection = milvus_client.has_collection(
        collection_name=settings.MILVUS_CHUNK_COLLECTION
    )

    if has_chunks_collection:
        logging.info("Milvus subject name collection already exists")
        milvus_client.load_collection(
            collection_name=settings.MILVUS_CHUNK_COLLECTION
        )

        return

    collection_schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_field=True,
    )

    collection_schema.add_field(field_name='pk', datatype=DataType.INT64, is_primary=True)

    collection_schema.add_field(field_name='file_title', datatype=DataType.VARCHAR, max_length=100, nullable=True)
    collection_schema.add_field(field_name='subject_name', datatype=DataType.VARCHAR, max_length=100, nullable=True)
    collection_schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=512, nullable=True)
    collection_schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512, nullable=True)
    collection_schema.add_field(field_name="part", datatype=DataType.INT8)
    collection_schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535, nullable=True)

    collection_schema.add_field(field_name='dense_vector', datatype=DataType.FLOAT_VECTOR, dim=settings.EMBEDDING_DIM)
    collection_schema.add_field(field_name='sparse_vector', datatype=DataType.SPARSE_FLOAT_VECTOR)

    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",  # Name of the vector field to be indexed
        index_name='dense_index',  # Name of the index to create
        index_type="HNSW",  # Type of the index to create
        metric_type="COSINE",  # Metric type used to measure similarity
        params={
            "M": 64,  # Maximum number of neighbors each node can connect to in the graph
            "efConstruction": 100  # Number of candidate neighbors considered for connection during index construction
        }
    )

    index_params.add_index(
        field_name="sparse_vector",  # Name of the sparse vector field to index
        index_type="SPARSE_INVERTED_INDEX",  # Type of the index to create
        index_name="sparse_ip_index",  # Name of the index to create
        metric_type="IP",  # Metric type used to measure similarity
        params={"inverted_index_algo": "DAAT_MAXSCORE"},
    )

    index_params.add_index(
        field_name="subject_name",  # Name of the field to index
        index_type="INVERTED",  # Specify INVERTED index type
        index_name="subject_name_index"  # Give your index a name
    )

    milvus_client.create_collection(
        collection_name=settings.MILVUS_CHUNK_COLLECTION,
        schema=collection_schema,
        index_params=index_params
    )

    milvus_client.load_collection(collection_name=settings.MILVUS_CHUNK_COLLECTION)


# todo 目前只完成了单次插入，咱未支持批量插入
def _insert_into_milvus(chunks:list):
    milvus_client = get_milvus_client()
    file_title = chunks[0].get('file_title')
    milvus_client.delete(
        collection_name=settings.MILVUS_CHUNK_COLLECTION,
        filter=f"file_title == '{file_title}'"
    )

    insert_data: dict = milvus_client.insert(
        collection_name=settings.MILVUS_CHUNK_COLLECTION,
        data=chunks
    )
    ids = insert_data.get('ids')
    chunks_size = len(chunks)
    if chunks_size == len(ids):
        #回显，把数据id存入state中
        for id,chunk in zip(ids,chunks):
            chunk['chunk_id'] = id
    else:
        logging.error('some chunks failed to insert,please check')
