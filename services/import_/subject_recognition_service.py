import logging
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from services.import_.document_split_service import _backup_chunks
from utils.rpm_limit_utils import rpm_limit

logging.basicConfig(level=logging.INFO)

from typing import Tuple, Any
from langchain_core.output_parsers import StrOutputParser
from model.model_provider import model_provider
from process.import_.state import ImportState
from utils.load_prompt import load_prompt
from pymilvus import MilvusClient, DataType
from config.settings import settings

milvus_client = MilvusClient(
    uri=settings.MILVUS_URL
)
embedding_function = BGEM3EmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL,
            device='cpu',
            use_fp16=False,
            normalize_embeddings=True  # 模型原生对稠密+稀疏向量做L2归一化
)
def subject_recognition(state:ImportState)->ImportState:
    chunks,file_title,md_path_obj = _validate_data_and_get_chunks(state)
    subject_name:str = _call_model_recognition(chunks, file_title)
    for chunk in chunks:
        chunk['subject_name'] = subject_name
    state['subject_name'] = subject_name
    chunks_save_path = md_path_obj.parent / 'chunks_with_subject_name.json'
    _backup_chunks(chunks, chunks_save_path)
    state['chunks'] = chunks
    _prepare_subject_name_milvus_collection()
    _insert_into_milvus(subject_name, file_title)
    return state

def _validate_data_and_get_chunks(state) -> Tuple[list[dict[str, Any]], str,Path]:
    chunks: list[dict[str, Any]] = state.get("chunks")
    file_title = state.get('file_name')
    md_path = state.get('md_path')
    if not chunks:
        logging.error("Chunks are missing")
        raise ValueError("Chunks are missing")
    if not md_path:
        logging.error('md_path is missing')
        raise ValueError('md_path is missing')

    md_path_obj = Path(md_path)
    if not md_path_obj.is_file():
        logging.error('md_path is not a file, please check the path')
        raise ValueError('md_path is not a file, please check the path')
    if not file_title:
        logging.error('file_title is missing')
        raise ValueError('file_title is missing')

    return chunks, file_title,md_path_obj

def _call_model_recognition(chunks:list[dict[str, Any]], file_title:str)->str:
    llm = model_provider.llm_model()
    context:str = ''
    for chunk in chunks:
        context = context + f'标题：{chunk.get('parent_title')},内容:{chunk.get('content')}'

    prompt = load_prompt("subject_recognition")

    chain = prompt | llm | StrOutputParser()
    subject_name = chain.invoke({"context": context, "file_title": file_title})
    #todo 兜底机制优化
    if not subject_name:
        subject_name = file_title
        logging.info('subject_name is empty, so use file_title as subject_name')

    return subject_name

def _prepare_subject_name_milvus_collection():
    has_subject_collection = milvus_client.has_collection(
        collection_name=settings.MILVUS_SUBJECT_NAME_COLLECTION
    )

    if has_subject_collection:
        logging.info("Milvus subject name collection already exists")
        milvus_client.load_collection(
            collection_name=settings.MILVUS_SUBJECT_NAME_COLLECTION
        )

        return

    collection_schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_field=True,
    )

    collection_schema.add_field(field_name='pk',datatype=DataType.INT64,is_primary=True)
    collection_schema.add_field(field_name='file_title',datatype=DataType.VARCHAR,max_length=100,nullable=True)
    collection_schema.add_field(field_name='subject_name',datatype=DataType.VARCHAR,max_length=100,nullable=True)
    collection_schema.add_field(field_name='dense_vector',datatype=DataType.FLOAT_VECTOR,dim=settings.EMBEDDING_DIM)
    collection_schema.add_field(field_name='sparse_vector',datatype=DataType.SPARSE_FLOAT_VECTOR)

    """
    创建索引优劣：
        优点：可以加快向量或者标量检索速度
        缺点：会增加开销，并且会由参数调整而导致召回率下降
        
    """

    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",  # Name of the vector field to be indexed
        index_name='dense_index',# Name of the index to create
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

    milvus_client.create_collection(
        collection_name=settings.MILVUS_SUBJECT_NAME_COLLECTION,
        schema=collection_schema,
        index_params=index_params
    )

    milvus_client.load_collection(collection_name=settings.MILVUS_SUBJECT_NAME_COLLECTION)
#todo 目前只完成了单次插入，咱未支持批量插入
def _insert_into_milvus(subject_name, file_title):
    embeddings = embedding_function.encode_documents([subject_name])
    dense_vector = embeddings['dense'][0]
    sparse_vector_raw = embeddings['sparse'][0].tocoo()
    sparse_vector = {int(i): float(v) for i, v in zip(sparse_vector_raw.coords[0], sparse_vector_raw.data)}
    milvus_client.delete(
        collection_name=settings.MILVUS_SUBJECT_NAME_COLLECTION,
        filter=f"file_title == '{file_title}'"
    )

    insert_data:dict = milvus_client.insert(
        collection_name=settings.MILVUS_SUBJECT_NAME_COLLECTION,
        data=[{
            "file_title": file_title,
            "subject_name": subject_name,
            "dense_vector": dense_vector,
            "sparse_vector": sparse_vector
        }]
    )
    logging.info(f'insert {subject_name} successed,count:{insert_data.get('insert_count')},ids:{insert_data.get('ids')}')