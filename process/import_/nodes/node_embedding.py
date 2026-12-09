from process.import_.state import ImportState
from services.import_.embedding_service import embedding_chunks


def node_embedding(state:ImportState)->ImportState:
    state = embedding_chunks(state)
    return state