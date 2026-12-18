from process.retrial.state import QueryState, create_test_state
from services.retrial.embedding_query_service import embedding_query


def node_embedding_query(state:QueryState)->QueryState:
    state = embedding_query(state)
    return {
        "embedding_query_result": state['embedding_query_result']
    }

if __name__ == '__main__':
    state = create_test_state(
        session_id="test_search_embedding_001",
        rewrite_query="HAK 180 烫金机怎么清洁外部设备?",
        subject_names=["HAK180烫金机"],
    )
    result = node_embedding_query(state)
    print(result)
