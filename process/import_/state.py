import  copy
from typing import TypedDict


class ImportState(TypedDict):

    import_file_path: str  # 入库的原文件地址
    md_path: str | None  # 明确的md地址 / 后续处理完图片地址
    pdf_path: str | None  # 明确的pdf的地址
    file_name: str  # 文件名
    output_dir: str  # 输出文件的文件夹地址

    md_content: str  # md的内容

    is_md_flag: bool  # 是md文件
    is_pdf_flag: bool  # 是pdf文件

    chunks: list[dict]  # 切块的内容(没有向量)
    chunks_with_vector: list[dict]  # 切块的内容(有向量)
    subject_name:str

graph_default_state:ImportState={
    "import_file_path": "",
    "md_path": None,
    "pdf_path": None,
    "file_name": "",
    "output_dir": "",
    "md_content": "",
    "is_md_flag": False,
    "is_pdf_flag": False,
    "chunks": [],
    "chunks_with_vector": [],
    "subject_name":""
}

def create_test_state(**kwargs)->ImportState:
    """

    Args:
        **kwargs: 默认state需要更新的值，以kv键值对传入

    Returns:
        更新后的state
    """
    state = copy.deepcopy(graph_default_state)#由于state中有list，dict这些嵌套对象，所以需要深拷贝
    state.update(kwargs)

    return state

def init_import_state(**kwargs)->ImportState:
    """

    Args:
        **kwargs: 默认state需要更新的值，以kv键值对传入

    Returns:
        更新后的state
    """
    state = copy.deepcopy(graph_default_state)#由于state中有list，dict这些嵌套对象，所以需要深拷贝
    state.update(kwargs)

    return state

