from process.retrial.state import QueryState
from services.retrial.title_recall_service import use_title_recall


def node_title_recall(state:QueryState)->QueryState:
    state = use_title_recall(state)
    return {
        "title_recall_result": state.get('title_recall_result')
    }
