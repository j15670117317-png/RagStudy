import logging
import re
from pathlib import Path
from typing import Tuple

from model.model_provider import model_provider
from process.import_.state import ImportState
from utils.load_prompt import load_prompt


def md_img_parse(state:ImportState)->ImportState:
    md_path_obj,md_content,imgs_path_obj = _validate_path_data(state)

    if not imgs_path_obj.is_dir() or not list(imgs_path_obj.iterdir()):
        logging.info('current md file has no images')
        return state

    images_context_info: list[tuple[str, Path, tuple[str, str]]] = _exact_images_context_info(md_content, imgs_path_obj)

    img_summary:dict[str,str] = _summary_images(images_context_info)
    pass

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
            logging.error('current dir has image,but image file type is not supported')
            raise RuntimeError('current dir has image,but image file type is not supported')

        image_name = img_path_obj.name
        image_re = r"\!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)"

        image_match = re.search(image_re,md_content)
        if not image_match:
            logging.error('current dir has image,but image not in md file')
            raise RuntimeError('current dir has image,but image not in md file')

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

def _summary_images(images_context_info:list[tuple[str, Path, tuple[str, str]]])->dict[str,str]:
    vision_model = model_provider.vision_model()
    for image_name, img_path_obj, image_context in images_context_info:
        #todo RPM限制
        image_summary_prompt = load_prompt('image_summary')

    pass