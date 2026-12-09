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

    chunks_path = settings.PROJECT_ROOT / 'output' / 'hak180产品安全手册' / 'chunks_with_subject_name.json'
    state = create_test_state(
        chunks = json.loads(chunks_path.read_text(encoding='utf-8'))
    )

    result = node_embedding(state)