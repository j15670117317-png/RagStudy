from process.import_.state import ImportState, create_test_state
from services.import_.embedding_service import embedding_chunks


def node_embedding(state:ImportState)->ImportState:
    state = embedding_chunks(state)
    return state


if __name__ == '__main__':
    from config.settings import settings
    import json
    import logging
    logging.basicConfig(level=logging.INFO)
    md_dir = settings.PROJECT_ROOT / 'output' / 'hak180产品安全手册'
    md_path = md_dir / 'hak180产品安全手册.md'
    chunks_path = md_dir / 'chunks_with_subject_name.json'

    state = create_test_state(
        file_title="hak180产品安全手册",
        file_name="hak180产品安全手册.pdf",
        chunks=json.loads(chunks_path.read_text(encoding='utf-8')),
        md_path=md_path
    )

    result = node_embedding(state)