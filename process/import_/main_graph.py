from langgraph.constants import END
from langgraph.graph import StateGraph

from process.import_.nodes.node_document_split import node_document_split
from process.import_.nodes.node_embedding import node_embedding
from process.import_.nodes.node_entry import node_entry
from process.import_.nodes.node_import_milvus import node_import_milvus
from process.import_.nodes.node_md_img_parse import node_md_img_parse
from process.import_.nodes.node_pdf_convert_md import node_pdf_convert_md
from process.import_.nodes.node_subject_recognition import node_subject_recognition
from process.import_.state import ImportState

import_graph_builder = StateGraph(ImportState)

import_graph_builder.add_node(node_entry)
import_graph_builder.add_node(node_pdf_convert_md)
import_graph_builder.add_node(node_md_img_parse)
import_graph_builder.add_node(node_subject_recognition)
import_graph_builder.add_node(node_document_split)
import_graph_builder.add_node(node_embedding)
import_graph_builder.add_node(node_import_milvus)


#为条件边创建条件判断函数
def condition_md_or_pdf(state:ImportState)->str:
    if state.get('is_md_flag'):
        return "node_md_img_parse"
    elif state.get('is_pdf_flag'):
        return "node_pdf_convert_md"
    else:
        return END


import_graph_builder.set_entry_point("node_entry")
import_graph_builder.add_conditional_edges(
    "node_entry",
    condition_md_or_pdf,
    {
        "node_md_img_parse":"node_md_img_parse",
        "node_pdf_convert_md":"node_pdf_convert_md",
        END:END
    }
)
import_graph_builder.add_edge("node_pdf_convert_md","node_md_img_parse")
import_graph_builder.add_edge("node_md_img_parse","node_document_split")
import_graph_builder.add_edge("node_document_split","node_subject_recognition")
import_graph_builder.add_edge("node_subject_recognition","node_embedding")
import_graph_builder.add_edge("node_embedding","node_import_milvus")
import_graph_builder.add_edge("node_import_milvus",END)

import_graph_app = import_graph_builder.compile()
