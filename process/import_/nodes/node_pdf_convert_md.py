import os

from config.settings import settings
from process.import_.state import ImportState, create_test_state
from services.import_.pdf_convert_service import pdf_convert_md


def node_pdf_convert_md(state:ImportState)->ImportState:

    state = pdf_convert_md(state)
    return state

if __name__ == '__main__':
    test_pdf_path = settings.DATA_DIR / 'HuaWeiUserGuide' / 'hak180产品安全手册.pdf'
    test_state = create_test_state(
        pdf_path=test_pdf_path,
        output_dir=os.path.join(settings.PROJECT_ROOT, "output"),
        file_name=test_pdf_path.stem
    )

    result = node_pdf_convert_md(test_state)
    print(result)
