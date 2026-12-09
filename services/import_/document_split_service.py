import json
import logging
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s: %(message)s")
import re

from pathlib import Path
from typing import Tuple, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from process.import_.state import ImportState

def document_split(state:ImportState)->ImportState:
    """
    实现思路：
    先按 Markdown 标题切。
    如果某个标题块超过 600，就二次切割。
    二次切割可能产生很多短片段。
    短片段语义不完整，检索效果差。
    所以把相邻短片段合并。
    """
    md_path_obj,md_content,file_title = _validate_state(state)
    chunks:list = _split_document_by_title(md_content,file_title)
    refine_chunks:list = _refine_split_or_merge_chunks(chunks)
    chunks_save_path = md_path_obj.parent / 'chunks.json'
    _backup_chunks(refine_chunks,chunks_save_path)
    state['chunks'] = refine_chunks
    return state

def _validate_state(state)->Tuple[Path,str,str]:
    md_content = state.get("md_content", "")
    md_path = state.get('md_path', "")
    file_name = state.get('file_name')
    if not md_path:
        logging.error('md path is empty now,please check')
        raise RuntimeError('md path is empty now,please check')

    md_path_obj = Path(md_path)
    if not md_path_obj.is_file():
        logging.error('md path is not a file,please check')
        raise RuntimeError('md path is not a file,please check')
    if not md_content:
        logging.warning('md content is empty now,use md_path to get md content')
        md_content = md_path_obj.read_text(encoding='utf-8')
        state['md_content'] = md_content
    if not file_name:
        logging.warning('file name is empty now,use md_path to get file name')
        file_name = md_path_obj.stem
        state['file_name'] = file_name

    return md_path_obj, md_content, file_name

def _split_document_by_title(md_content:str, file_title:str)->list[dict[str,Any]]:
    """
    对md文档进行初切，并且处理文档异常情况
    对100个文档勘查之后发现以下问题：
    1.有些文档标题前存在正文内容
    2.有连续标题
    3.
    """

    md_content_lines:list = md_content.split('\n')
    is_code:bool = False
    current_lines:list = []
    re_title = re.compile(r"^\s*#{1,5}\s.+")
    is_continue_title = False
    current_title:str | None = None
    chunks:list[dict[str,Any]] = []
    for md_line in md_content_lines:
        cur_line:str = md_line.strip()
        if not cur_line:
            logging.debug('current line is empty,will continue')
            continue

        if cur_line.startswith('```') or cur_line.startswith('~~~'):
            is_code = not is_code
            current_lines.append(cur_line)
            logging.debug('current line is code line,will continue')
            continue

        if not is_code and re_title.match(cur_line):
            """
            为了处理以下这种情况：
                # A
                ## B
                正文
            """
            if is_continue_title:
                current_title = current_title + '\n' + cur_line
                title_list = current_title.split('\n')
                title_list.extend(current_lines[len(title_list)-1:])
                current_lines = title_list
                logging.debug('current title is continue title,added to current lines')
                continue

            if not current_title and current_lines:
                temp_list = [cur_line]
                temp_list.extend(current_lines)
                current_lines = temp_list
                current_title = cur_line
                is_continue_title = True
                continue

            if current_lines:
                chunks.append({
                    'file_title':file_title,
                    'title':current_title,
                    'content':'\n'.join(current_lines)
                })
            is_continue_title = True
            current_title = cur_line
            current_lines = [cur_line]
        else:
            is_continue_title = False
            current_lines.append(cur_line)
    if current_lines:
        chunks.append({
            'file_title': file_title,
            'title': current_title,
            'content': '\n'.join(current_lines)
        })
    return chunks

def _long_document_split(chunk)->list:
    split_chunks = []
    content = chunk.get('content')
    title = chunk.get('title')
    file_title = chunk.get('file_title')

    text_content = content[len(title)+1:]

    spliter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", "、"],
        chunk_size=600-len(title)-1, #以正文长度为判断依据
        chunk_overlap=50
    )

    for chunk_id,split_chunk in enumerate(spliter.split_text(text_content),start=1):
        split_chunks.append({
            'file_title':file_title,
            'title':f'{title}_{chunk_id}',
            'content':title + '\n' +split_chunk,
            'parent_title':title,
            'part':chunk_id
        })

    return split_chunks

def _short_document_merge(chunks)->list:
    """
    借鉴双指针思想，对短片段进行合并
    """
    pre_chunk = {}
    final_chunks = []
    for current_chunk in chunks:
        if not pre_chunk:
            pre_chunk = current_chunk
            logging.debug('current loop is the first chunk,will continue')
            continue

        pre_content = pre_chunk.get('content')
        if len(pre_content) < 400:
            pre_parent_title = pre_chunk.get('parent_title')
            cur_parent_title = current_chunk.get('parent_title')
            if pre_parent_title and (pre_parent_title == cur_parent_title):
                current_content = current_chunk.get('content')
                if len(pre_content + current_content[len(cur_parent_title)+1:])< 1000:
                    pre_chunk['content'] = pre_content + current_content[len(cur_parent_title)+1:]
                    pre_chunk['part'] = current_chunk['part']
                    logging.info(f'merged chunk,parent_title:{pre_parent_title},title:{pre_chunk.get("title")},content length:{len(pre_chunk.get("content"))}')
                else:
                    final_chunks.append(pre_chunk)
                    pre_chunk = current_chunk
            else:
                final_chunks.append(pre_chunk)
                pre_chunk = current_chunk
        else:
            final_chunks.append(pre_chunk)
            pre_chunk = current_chunk
    final_chunks.append(pre_chunk)
    return final_chunks

def _refine_split_or_merge_chunks(chunks)->list[dict[str,Any]]:
    """
    Args:
        chunks: list[
                    {
                    'file_title': str,
                    'title': str,
                    'content': str
                    }
                ]
    Returns:
        refine_chunks: list[
            {
                'file_title':file_title,
                'title':f'{title}_{chunk_id}',
                'content':title + '\n' +split_chunk,
                'parent_title':title,
                'part':chunk_id
            }
        ]
    """
    refine_chunks = []
    for chunk in chunks:
        if len(chunk.get('content'))>600:
            logging.debug(f'{chunk.get('title')} chunk is too long,will split')
            refine_chunks.extend(_long_document_split(chunk))
        else:
            logging.debug(f'{chunk.get('title')} chunk is not too long,do not split')
            refine_chunks.append(chunk)

    refine_chunks=_short_document_merge(refine_chunks)

    for chunk in refine_chunks:
        if "parent_title" not in chunk:
            chunk["parent_title"] = chunk.get("title")
        if "part" not in chunk:
            chunk["part"]         = 1
    return  refine_chunks

    return refine_chunks

def _backup_chunks(chunks,chunks_save_path:Path):
    chunks_save_path.write_text(json.dumps(chunks,indent=4,ensure_ascii=False),encoding='utf-8')
