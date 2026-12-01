import logging
from pathlib import Path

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
    elif file_path.lower().endswith('.pdf'):
        state['is_md_flag'] = False
        state['pdf_path'] = file_path
        state['is_pdf_flag'] = True
        state['md_path'] = None
    else:
        state['is_md_flag'] = False
        state['pdf_path'] = None
        state['is_pdf_flag'] = False
        state['md_path'] = None

    import_file_path_obj:Path = Path(file_path)
    state['file_name'] = import_file_path_obj.stem

    return state
