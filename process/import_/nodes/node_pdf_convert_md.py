from process.import_.state import ImportState
from services.import_.pdf_convert_service import pdf_convert_md


def node_pdf_convert_md(state:ImportState)->ImportState:

    state = pdf_convert_md(state)
    return state
