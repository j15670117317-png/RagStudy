import logging
from pathlib import Path

from config.settings import settings
from process.import_.state import ImportState


def resolve_input_file(state:ImportState)->ImportState:
    file_path = state.get('import_file_path',None)

    if file_path is None:
        logging.error('import_file_path为空，还未赋值')
        raise ValueError('import_file_path为空，还未赋值')

    if file_path.lower().endswith('.md'):
        state['is_md_flag'] = True
        state['md_path'] = file_path
        state['is_pdf_flag'] = False
        state['pdf_path'] = None
        state['output_dir'] = settings.CRAWL_PROCESS_DIR
    elif file_path.lower().endswith('.pdf'):
        state['is_md_flag'] = False
        state['pdf_path'] = file_path
        state['is_pdf_flag'] = True
        state['md_path'] = None
        state['output_dir'] = settings.PDF_PROCESS_DIR
    else:
        state['is_md_flag'] = False
        state['pdf_path'] = None
        state['is_pdf_flag'] = False
        state['md_path'] = None

    file_name = state.get("file_name")

    if file_name:
        state["file_name"] = Path(file_name).stem
    else:
        state["file_name"] = Path(file_path).stem

    return state
