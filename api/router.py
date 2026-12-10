import logging

from process.import_.main_graph import import_graph_app
from process.import_.state import create_test_state

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
import os.path

import aiofiles.tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool

from schemas.schemas import UploadResponse, QueryResponse, QueryRequest
from services.ingestion.ingestion_processor import IngestionProcessor
from services.query_service import QueryService
from services.retrial_service import RetrialService

router = APIRouter()
retrieval_service = RetrialService()
query_service = QueryService()
ingestion_processor=IngestionProcessor()
@router.post("/upload",response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    try:
        file_name = file.filename
        file_suffix=os.path.splitext(file_name)[1]
        temp_file_path = ""
        async with aiofiles.tempfile.NamedTemporaryFile(delete=False,suffix=file_suffix) as temp_file:
            while content:=await file.read(1024*1024):
                await temp_file.write(content)

            temp_file_path = temp_file.name

        test_md_state = create_test_state(
            import_file_path=temp_file_path,
            file_name=file_name
        )
        import_graph_app.invoke(test_md_state)

        return UploadResponse(
            status="success",
            message="文档上传知识库成功",
            file_name=file.filename,
            chunks_added=1
        )
    except Exception as e:
        logging.exception(f"file {file.filename} load failed")
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            logging.info(f"临时文件:{temp_file_path}已删除...")

@router.post("/query", response_model=QueryResponse, summary="查询知识库")
async def query(request: QueryRequest):
    """
    查询知识库
    Args:
        request: 用户的输入请求

    Returns:
        QueryResponse： 模型的结果以及原始问题

    """
    try:
        # 1. 判断用户问题
        user_question = request.question
        if not user_question:
            raise HTTPException(status_code=500, detail="查询问题不存在")

        # 2. 调用检索器的检索方法
        retrieval_context = retrieval_service.retrial(user_question)

        # 3. 调用查询器的查询方法
        answer = query_service.generate_answer(user_question, retrieval_context)

        # 4. 封装到响应数据模型
        return QueryResponse(
            question=user_question,
            answer=answer
        )
    except Exception as e:
        logger.exception(f"调用查询知识库服务失败:原因:{str(e)}")
        raise HTTPException(status_code=500,detail="服务内部出现异常")