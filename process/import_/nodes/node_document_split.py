
from process.import_.state import ImportState, create_test_state
from services.import_.document_split_service import document_split


def node_document_split(state:ImportState)->ImportState:
    state = document_split(state)
    return state

if __name__ == '__main__':
    import os
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from config.settings import settings
    from process.import_.nodes.node_md_img_parse import node_md_img_parse
    md_path = os.path.join('output/hak180产品安全手册', 'hak180产品安全手册.md')

    state = create_test_state(
        md_path=settings.PROJECT_ROOT / md_path,
        file_title='hak180产品安全手册',
        output_dir= settings.PROJECT_ROOT / 'output'
    )
    test_result = node_document_split(state)
    final_chunks = test_result.get('chunks')
    for index,chunk in enumerate(final_chunks):
        logging.info(f"第{index}块,parent_title:{chunk.get('parent_title')},"
                    f"title:{chunk.get('title')},part:{chunk.get('part')},内容长度:{len(chunk.get('content'))}")