import base64
import logging

from utils.rpm_limit_utils import rpm_limit

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s: %(message)s")
import re
from mimetypes import guess_type
from pathlib import Path
from typing import Tuple

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from minio import Minio
from minio.deleteobjects import DeleteObject

from config.settings import settings
from model.model_provider import model_provider
from process.import_.state import ImportState
from utils.load_prompt import load_prompt

minio_client = Minio(
    endpoint=settings.MINIO_ENDPOINT,
    access_key=settings.MINIO_ACCESS_KEY,
    secret_key=settings.MINIO_SECRET_KEY,
    secure=settings.MINIO_SECURE
)



def md_img_parse(state:ImportState)->ImportState:
    md_path_obj,md_content,imgs_path_obj = _validate_path_data(state)

    if not imgs_path_obj.is_dir() or not list(imgs_path_obj.iterdir()):
        logging.info('current md file has no images')
        return state

    images_context_info: list[tuple[str, Path, tuple[str, str]]] = _exact_images_context_info(md_content, imgs_path_obj)

    img_summary:dict[str,str] = _summary_images(images_context_info,md_path_obj.stem)

    img_url:dict[str,str] = _upload_minio_return_url(images_context_info,md_path_obj.stem)

    new_md_content:str = _replace_md_content(md_content,img_summary,img_url)

    new_md_path_obj:Path = _backup_md_file(new_md_content,md_path_obj)

    state['md_content'] = new_md_content
    state['md_path'] = str(new_md_path_obj)

    return state

def _validate_path_data(state:ImportState)->Tuple[Path,str,Path]:
    md_path = state.get('md_path')
    if not md_path:
        logging.error('md path is empty')
        raise RuntimeError('md path is empty')

    md_path_obj:Path = Path(md_path)
    if not md_path_obj.is_file():
        logging.error('md path is not empty,but it is not a file')
        raise FileNotFoundError('md path is not empty,but it is not a file')

    md_content = md_path_obj.read_text(encoding='utf-8')

    state['md_content'] = md_content

    imgs_path = md_path_obj.parent / 'images'

    return md_path_obj,md_content,imgs_path

def _exact_images_context_info(md_content:str, imgs_path_obj:Path)->list[Tuple[str,Path,tuple[str,str]]]:
    images_contexts_list:list[Tuple[str,Path,tuple[str,str]]] = []
    for img_path_obj in imgs_path_obj.iterdir():

        if img_path_obj.suffix not in ['.png', '.jpg', '.jpeg', '.gif']:
            logging.warning('current dir has image,but image file type is not supported,continue next')
            continue

        image_name = img_path_obj.name
        image_re = r"\!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)"

        image_match = re.search(image_re,md_content)
        if not image_match:
            logging.error('current dir has image,but image not in md file,continue next')#可能提取图片中有表格
            continue

        start = image_match.start()
        end = image_match.end()
        #todo 1.上下文长度选择问题：消融找最佳长度 2.连续图片的问题，如果一个图片前后都是图片，那么100字符找不到最近的上下文，只能找到其他图片的引用
        image_pre_context = md_content[max(start-100,0):start]
        image_pos_context = md_content[end:min(len(md_content),end+100)]

        image_context = (
            img_path_obj.name,
            img_path_obj,
            (image_pre_context, image_pos_context)
        )
        images_contexts_list.append(image_context)

    return images_contexts_list

def _summary_images(images_context_info:list[tuple[str, Path, tuple[str, str]]],file_name:str)->dict[str,str]:
    image_summary_prompt = load_prompt('image_summary')
    vision_model = model_provider.vision_model()
    reader_text_prompt = image_summary_prompt | RunnableLambda(lambda value:value.to_string())

    image_prompt = ChatPromptTemplate.from_messages(messages=[
        ('human',[
            {
                'type':'text',
                'text':"{summary_image_prompt}"
            },
            {
                'type':'image_url',
                'image_url':{
                    'url':"{image_url}"
                }
            }
        ])
    ])

    chain = (
            RunnablePassthrough.assign(summary_image_prompt=reader_text_prompt)
            | image_prompt
            | vision_model
            | StrOutputParser()
        )

    image_summary:dict[str,str] = {}
    for image_name, img_path_obj, image_context in images_context_info:
        rpm_limit(windows_size=1000,windows_second=60)
        logging.info(f"Processing image: {image_name}")
        image_data_base64 = base64.b64encode(img_path_obj.read_bytes()).decode('utf-8')
        image_mimetype = guess_type(image_name)[0]
        image_summary[img_path_obj.stem] = chain.invoke({
            'pre_context':image_context[0],
            'pos_context':image_context[1],
            "image_path": file_name,
            'image_url':f'data:{image_mimetype};base64,{image_data_base64}'
        })
        logging.info(f"Processing image {image_name} is complete")
    return image_summary

def _upload_minio_return_url(images_context_info:list[tuple[str, Path, tuple[str, str]]],file_name:str)->dict[str,str]:
    images_url:dict[str,str] = {}
    protocol = "https" if settings.MINIO_SECURE else "http"
    prefix = f"upload-images/{file_name}/"

    select_object_list = minio_client.list_objects(
        bucket_name=settings.MINIO_BUCKET_NAME,
        prefix=prefix
    )

    delete_object_list = [DeleteObject(obj.object_name) for obj in select_object_list]

    if delete_object_list:
        errors = minio_client.remove_objects(
            bucket_name=settings.MINIO_BUCKET_NAME,
            delete_object_list=delete_object_list
        )
        for error in  errors:
            logging.error(f'Error occurred when removing objects: {error}')

    for image_name, img_path_obj, _ in images_context_info:
        object_name = f"upload-images/{file_name}/{image_name}"
        try:
            minio_client.fput_object(
                bucket_name=settings.MINIO_BUCKET_NAME,
                object_name=object_name,
                file_path=str(img_path_obj),
                content_type=guess_type(image_name)[0]
            )

            images_url[img_path_obj.stem] = (
                f"{protocol}://{settings.MINIO_ENDPOINT}/"
                f"{settings.MINIO_BUCKET_NAME}/{object_name}"
            )
        except Exception as e :
            logging.error(f"Error occurred when uploading {image_name}: {e}")
    return images_url

def _replace_md_content(md_content:str, img_summaries:dict[str,str], img_url:dict[str,str])->str:
    for img_name,img_summary in img_summaries.items():
        img_url_str = img_url.get(img_name)

        if not img_url_str:
            continue
        image_re = re.compile(r"\!\[.*?\]\(.*?" + re.escape(img_name) + r".*?\)")

        md_content = image_re.sub(f"![{img_summary}]({img_url_str})", md_content)

    return md_content

def _backup_md_file(new_md_content:str,md_path_obj:Path)->Path:
    new_md_path_obj:Path = md_path_obj.with_name(f"{md_path_obj.stem}_new.md")
    new_md_path_obj.write_text(new_md_content, encoding='utf-8')
    return new_md_path_obj