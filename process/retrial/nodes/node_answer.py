from process.retrial.state import QueryState
from services.retrial.answer_service import answer_by_llm


def node_answer(state:QueryState)->QueryState:
    state = answer_by_llm(state)
    return state
