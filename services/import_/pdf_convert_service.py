import logging
from pathlib import Path

import requests

from config.settings import settings
from process.import_.state import ImportState



def pdf_convert_md(state:ImportState)->ImportState:
    # 1. 获取请求参数并且校验 -> 函数  pdf_path , local_dir
    pdf_path_obj,output_dir_obj = _validate_data_and_path(state)
    # 2. minerU申请解析和文件上传以及轮询获取解析结果
    zip_url = _upload_Pdf_and_parse(pdf_path_obj)
    # 3. 下载并解压md文件以及重命名工作
    # 4. 更新state md_path属性
    return state

def _validate_data_and_path(state:ImportState)->tuple[Path,Path]:
    """

    Args:
        state: 传入全局state，该函数会对里面的pdf_path和output_dir进行验证

    Raises:
        ValueError: 如果pdf_path为空，或者pdf_path不是文件，则会抛出异常

    Returns:
        tuple[Path,Path]: 返回pdf_path和output_dir的Path对象
    """
    pdf_path = state['pdf_path']
    output_dir = state['output_dir']

    if not pdf_path:
        logging.error("PDF path is required")
        raise ValueError("PDF path is required")

    if not output_dir:
        output_path = Path(__file__).parents[2] / 'output'
        logging.warning("Output path is null, using default output directory")

    pdf_path_obj:Path = Path(pdf_path)
    output_dir_obj:Path = Path(output_dir)

    if not pdf_path_obj.is_file():
        logging.error("PDF file does not exist")
        raise ValueError("PDF file does not exist")

    if not output_dir_obj.is_dir():
        logging.warning("Output directory does not exist, will be created")
        output_dir_obj.mkdir(parents=True, exist_ok=True)

    return pdf_path_obj,output_dir_obj


def _upload_Pdf_and_parse(pdf_path_obj:Path)->str:
    """
    上传pdf并解析，这里使用minerU工具，具体详情参考minerU文档
    Args:
        pdf_path_obj: pdf文件路径

    Returns:

    """
    token = settings.MINERU_API_KEY
    url = f"{settings.MINERU_BASE_URL}/file-urls/batch"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    data = {
        "files": [
            {"name": f"{pdf_path_obj.name}"}
        ],
        "model_version": "vlm"
    }

    response = requests.post(url, headers=header, json=data,timeout=600)

    response_status = response.status_code

    if response_status != 200:
        logging.error(f"Network Error uploading PDF: {response.status_code}")
        raise RuntimeError(f"Network Error uploading PDF: {response.status_code}")

    response_result = response.json()
    code = response_result.get('code',-1)

    if code != 0 :
        logging.error(f"Error uploading PDF: {response_result.get('message')}")
        raise RuntimeError(f"Error uploading PDF: {response_result.get('message')}")

    batch_id = response_result.get('data').get('batch_id')
    urls = response_result.get('data').get('file_urls')

    if not batch_id:
        logging.error("Error uploading PDF: batch_id is null")
        raise RuntimeError("Error uploading PDF: batch_id is null")
    if not urls:
        logging.error("Error uploading PDF: urls is null")
        raise RuntimeError("Error uploading PDF: urls is null")

    url = urls[0]



    pass

