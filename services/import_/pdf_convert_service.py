import logging
import shutil
import time
import requests
from pathlib import Path
from config.settings import settings
from process.import_.state import ImportState

def pdf_convert_md(state:ImportState)->ImportState:
    """

    简要概述当前函数的功能：
        1.首先需要对传入的state参数进行校验，获取pdf的路径和pdf解析后的输出目录参数
        2.将pdf上传至minerU服务器进行解析，这里采用批次上传，并且轮询获取解析结果
        3.minerU解析后的结果包含一个url，需要对url进行下载并解压，得到md文件，并且保存在本地
        4.将md文件的路径保存在state中，以便后续处理

    """
    # 1. 获取请求参数并且校验 -> 函数  pdf_path , local_dir
    pdf_path_obj,output_dir_obj = _validate_data_and_path(state)
    # 2. minerU申请解析和文件上传以及轮询获取解析结果
    zip_url = _upload_Pdf_and_parse(pdf_path_obj)
    # 3. 下载并解压md文件以及重命名工作
    zip_path_obj:Path = _download_and_unzip(zip_url,output_dir_obj,state.get('file_name'))
    # 4. 更新state md_path属性
    state['md_path'] = str(zip_path_obj)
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
        output_dir = Path(__file__).parents[2] / 'output' /'default_pdf'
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
    with requests.Session() as session:
        data = pdf_path_obj.read_bytes()
        session.trust_env = False
        response = session.put(url=url, data=data)
        status_code = response.status_code
        if status_code != 200:
            logging.error('Error uploading PDF: status_code is {}'.format(status_code))
            raise RuntimeError('Error uploading PDF: status_code is {}'.format(status_code))

    exact_parse_result_url = f'{settings.MINERU_BASE_URL}/extract-results/batch/{batch_id}'
    queued_at = time.time()
    running_at = None
    while True:
        response = requests.get(url=exact_parse_result_url, headers=header)
        if response.status_code != 200:
            if 500<=response.status_code<600:
                logging.warning('Get parse result exception: {}'.format(response.status_code))
                time.sleep(5)
                continue
            else:
                logging.error('Get parse result status code exception:{}'.format(response.status_code))
                raise RuntimeError('Get parse result status code exception:{}'.format(response.status_code))

        response_dict = response.json()
        code = response_dict.get('code', -1)
        if code != 0:
            logging.error('Get parse result exception: {}'.format(response_dict.get('message')))
            raise RuntimeError('Get parse result exception: {}'.format(response_dict.get('message')))

        data_dict:dict = response_dict.get('data').get('extract_result')[0]
        data_status = data_dict.get('state')

        if data_status == 'done':
            full_zip_url = data_dict.get('full_zip_url')
            logging.info('Get parse result success {}'.format(full_zip_url))
            return full_zip_url
        elif data_status == 'failed':
            logging.error(f'Get parse result failed：reason{data_dict.get('err_msg')}')
            raise RuntimeError(f'Get parse result failed：reason{data_dict.get('err_msg')}')
        elif data_status == 'running':
            running_at = running_at or time.time()
            if time.time() - running_at > 2400:
                raise TimeoutError('parse timeout')
        else:
            if time.time() - queued_at > 900:
                raise TimeoutError(f'queue timeout, state={data_status}')
            logging.warning('task is not done,will retry')
            time.sleep(5)
            continue
    return '解析失败'

def _download_and_unzip(zip_url, output_dir_obj,file_name:str)->Path:
    response = requests.get(url=zip_url)

    if response.status_code != 200:
        logging.error('Download zip error:{}'.format(response.status_code))
        raise RuntimeError('Download zip error:{}'.format(response.status_code))

    zip_path_obj:Path = output_dir_obj / f'{file_name}.zip'
    zip_path_obj.write_bytes(response.content)

    zip_dir_obj = output_dir_obj / file_name
    if zip_dir_obj.is_dir():
        shutil.rmtree(zip_dir_obj)
    zip_dir_obj.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(filename=zip_path_obj,extract_dir=zip_dir_obj)

    md_files_list:list[Path] = list(zip_dir_obj.rglob('*.md'))

    if not md_files_list:
        logging.error('unpack success,but no md file')
        raise RuntimeError('unpack success,but no md file')

    if zip_path_obj:
        zip_path_obj.unlink()
        logging.info('delete zip file:{}'.format(zip_path_obj.name))
    for md_file in md_files_list:
        if md_file.stem == file_name:
            logging.info('md file name:{}'.format(md_file.name))
            return md_file
        if md_file.stem == 'full':
            new_md_file_obj:Path = md_file.rename(md_file.with_name(f'{file_name}.md'))
            logging.info('md file name:{}'.format(new_md_file_obj.name))
            return new_md_file_obj


    logging.error('unpack success,but filename exception')
    raise FileNotFoundError('unpack success,but filename exception')

