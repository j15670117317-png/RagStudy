
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from config.settings import settings
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Vector_Store_Repository:
    def __init__(self):
        self.embedding_function = OpenAIEmbeddings(
            api_key=settings.API_KEY,
            model=settings.EMBEDDING_MODEL,
            base_url=settings.BASE_URL,
            check_embedding_ctx_length=False,
            dimensions=1024

        )
        self.chroma_collection = Chroma(
            "multi_agent",
            embedding_function=self.embedding_function,
            persist_directory=settings.VECTOR_STORE_PATH
        )

    def add_document(self, documents: list,batch_size:int=16)->int:
        documents_chunks_size = len(documents)
        chunks_added_size=0
        for i in range(0, documents_chunks_size, batch_size):
            try:
                cur_chunks = documents[i:i+batch_size]
                chunks_added_ids = self.chroma_collection.add_documents(cur_chunks)
                chunks_added_size=chunks_added_size+len(chunks_added_ids)
            except Exception as e:
                logger.info(f'当前第{i}个chunks保存向量数据库失败')

        return chunks_added_size


