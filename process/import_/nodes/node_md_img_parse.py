import logging
import os

from config.settings import settings
from process.import_.state import ImportState, create_test_state
from services.import_.md_img_service import md_img_parse


def node_md_img_parse(state:ImportState)->ImportState:
    state = md_img_parse(state)
    return state

if __name__ == '__main__':
    md_path = os.path.join('output/hak180产品安全手册','hak180产品安全手册.md')

    state = create_test_state(
        md_path=settings.PROJECT_ROOT / md_path
    )

    test_result = node_md_img_parse(state)
    print(test_result)
