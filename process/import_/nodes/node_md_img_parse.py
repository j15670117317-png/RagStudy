from process.import_.state import ImportState
from services.import_.md_img_service import md_img_parse


def node_md_img_parse(state:ImportState)->ImportState:
    state = md_img_parse(state)
    return state