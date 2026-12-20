from pathlib import Path

from pydantic_settings import BaseSettings,SettingsConfigDict
import os

class Settings(BaseSettings):
    API_KEY: str = os.environ.get("API_KEY")
    BASE_URL: str = os.environ.get("BASE_URL")
    MODEL: str = os.environ.get("MODEL")
    EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL")

    RERANK_MODEL: str = os.environ.get("RERANK_MODEL")
    RERANK_MODEL_DEVICES: str = os.environ.get("RERANK_MODEL_DEVICES", "cpu")
    RERANK_MODEL_USE_FP16: bool = os.environ.get("RERANK_MODEL_USE_FP16", False)


    VISION_MODEL:str = os.environ.get("VISION_MODEL")

    EVAL_MODEL:str = os.environ.get("EVAL_MODEL")
    # knowledge/config
    KNOWLEDGE_BASE_URL:str=os.environ.get("KNOWLEDGE_BASE_URL")

    PROJECT_ROOT:Path = Path(__file__).parents[1]
    
    VECTOR_STORE_PATH: Path = PROJECT_ROOT /  "chroma_kb"

    #Data directories configuration
    DATA_DIR: Path = PROJECT_ROOT / "data"

    CRAWL_DIR: Path = DATA_DIR / "crawl"
    USER_GUIDE_DIR: Path = DATA_DIR / "UserGuide"

    OUTPUT_DIR: Path = PROJECT_ROOT / "output"

    CRAWL_PROCESS_DIR: Path = OUTPUT_DIR / "MD"
    PDF_PROCESS_DIR: Path = OUTPUT_DIR / "PDF"

    # Text splitting configuration
    CHUNK_SIZE: int = 3000
    CHUNK_OVERLAP: int = 200

    # Retrieval configuration
    TOP_ROUGH: int = 50
    TOP_FINAL: int = 5

    # MinerU config
    MINERU_API_KEY: str = os.environ.get("MINERU_API_KEY")
    MINERU_BASE_URL: str = os.environ.get("MINERU_BASE_URL")

    #MinIO config
    MINIO_ENDPOINT: str = os.environ.get("MINIO_ENDPOINT")
    MINIO_ACCESS_KEY: str = os.environ.get("MINIO_ACCESS_KEY")
    MINIO_SECRET_KEY: str = os.environ.get("MINIO_SECRET_KEY")
    MINIO_BUCKET_NAME: str = os.environ.get("MINIO_BUCKET_NAME")
    MINIO_SECURE: bool = os.environ.get("MINIO_SECURE",False)

    #Milvus config
    MILVUS_URL: str = os.environ.get("MILVUS_URL")
    MILVUS_SUBJECT_NAME_COLLECTION: str = os.environ.get("MILVUS_SUBJECT_NAME_COLLECTION")
    MILVUS_CHUNK_COLLECTION: str = os.environ.get("MILVUS_CHUNK_COLLECTION")
    EMBEDDING_DIM: int = os.environ.get("EMBEDDING_DIM")

    #Mongdb config
    MONGODB_URL:str = os.environ.get("MONGODB_URL")
    MONGO_DB_NAME:str = os.environ.get('MONGO_DB_NAME')
    MONGO_CHAT_COLLECTION:str = os.environ.get('MONGO_CHAT_COLLECTION')

    #Al Bailian MCP config
    AL_BAILIAN_API_KEY:str = os.environ.get("AL_BAILIAN_API_KEY")
    AL_BAILIAN_BASE_URL: str = os.environ.get("AL_BAILIAN_BASE_URL")

    #Dynamic truncation config
    MAX_TRUNCATE_LENGTH:int = os.environ.get("MAX_TRUNCATE_LENGTH")
    MIN_TRUNCATE_LENGTH:int = os.environ.get("MIN_TRUNCATE_LENGTH")
    TRUNCATE_RATIO:float = os.environ.get("TRUNCATE_RATIO")
    TRUNCATE_ABS:float = os.environ.get("TRUNCATE_ABS")

    #Dashscope config
    DASHSCOPE_API_KEY: str = os.environ.get("DASHSCOPE_API_KEY")
    DASHSCOPE_BASE_URL: str = os.environ.get("DASHSCOPE_BASE_URL")
    DASHSCOPE_MODEL:str = os.environ.get("DASHSCOPE_MODEL")
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / '.env',
        env_file_encoding="utf-8",
        extra="ignore"
    )

# 必须要实例化
settings = Settings()
