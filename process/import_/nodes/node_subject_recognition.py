from process.import_.state import ImportState
from services.import_.subject_recognition_service import subject_recognition


def node_subject_recognition(state:ImportState) -> ImportState:
    state = subject_recognition(state)
    return state
