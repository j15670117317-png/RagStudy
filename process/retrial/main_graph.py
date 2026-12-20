from langgraph.constants import END
from langgraph.graph import StateGraph

from process.retrial.nodes.node_answer import node_answer
from process.retrial.nodes.node_embedding_query import node_embedding_query
from process.retrial.nodes.node_hyde_query import node_hyde_query
from process.retrial.nodes.node_rerank import node_rerank
from process.retrial.nodes.node_rewrite import node_rewrite
from process.retrial.nodes.node_rrf import node_rrf
from process.retrial.nodes.node_title_recall import node_title_recall
from process.retrial.nodes.node_web_query import node_web_query
from process.retrial.state import QueryState

builder = StateGraph(QueryState)

builder.add_node(node_rewrite)
builder.add_node(node_embedding_query)
builder.add_node(node_hyde_query)
builder.add_node(node_web_query)
builder.add_node(node_title_recall)
builder.add_node(node_rrf)
builder.add_node(node_rerank)
builder.add_node(node_answer)

builder.set_entry_point("node_rewrite")

def entry_mutil_recall(state:QueryState):
    answer = state.get('answer')
    if answer:
        return "node_answer"
    else:
        return "node_embedding_query", "node_hyde_query", "node_web_query","node_title_recall"

builder.add_conditional_edges(
    "node_rewrite",
    entry_mutil_recall,
    {
        "node_answer": "node_answer",
        "node_embedding_query": "node_embedding_query",
        "node_hyde_query": "node_hyde_query",
        "node_web_query": "node_web_query",
        "node_title_recall": "node_title_recall"
    }
)

builder.add_edge("node_embedding_query", "node_rrf")
builder.add_edge("node_hyde_query", "node_rrf")
builder.add_edge("node_web_query", "node_rrf")
builder.add_edge("node_title_recall", "node_rrf")
builder.add_edge("node_rrf","node_rerank")
builder.add_edge("node_rerank", "node_answer")
builder.add_edge("node_answer", END)

retrial_graph_app = builder.compile()
