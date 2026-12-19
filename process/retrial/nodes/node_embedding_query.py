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
        rewrite_query="激光打印机卡纸了，应该怎么处理？",
        subject_names=["激光打印机"],
    )
    result = node_embedding_query(state)
    print(result)
