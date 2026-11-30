import os
import sys
from pathlib import Path

from langchain_community.document_loaders import UnstructuredMarkdownLoader, TextLoader
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_text_splitters import RecursiveCharacterTextSplitter

from repositories.vector_store_repositories import Vector_Store_Repository
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 切分器必须是全局单例：入库和标题召回两处共用，
# 保证 chunk 编号 {document_id}_{i:03d} 在两处一致
CHUNK_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=200,
    separators=[
        "\n##",
        "\n#",
        "\n\n",
        "\n",
        " ",
        ""
    ]
)

class IngestionProcessor:
    def __init__(self):
        self.vector_store = Vector_Store_Repository()
        self.splitter = CHUNK_SPLITTER
    def ingest(self, md_path:str,origin_name:str=None)->int:
        md_file = ""
        md_content = ""
        try:
            md_file = TextLoader(file_path=md_path).load()
            md_content = md_file[0].page_content
        except Exception as e:
            logger.exception(f"Failed to load {md_path}: {e}")
            return 0
        final_chunks_list = []
        md_file[0].metadata['document_id'] = origin_name[:4]
        if len(md_content) < 1500:
            md_file[0].metadata['title'] = origin_name if origin_name else md_file[0].metadata['source']
            md_file[0].page_content =f"当前文档来源于:{md_file[0].metadata['title']}\n{md_file[0].page_content}"
            md_file[0].metadata['chunk_ids'] = f"{md_file[0].metadata['document_id']}_000"
            final_chunks_list.append(md_file[0])
        else:
            documents = self.splitter.split_documents(md_file)
            for i,document in enumerate(documents):

                metadata = document.metadata
                title = origin_name if origin_name else metadata['source']
                metadata['title'] = title
                metadata['chunk_ids'] = f"{metadata['document_id']}_{i:03d}"
                document.page_content = f"当前文档来源于:{title}\n{document.page_content}"
                print(f'metadata:{document.metadata}')
            final_chunks_list.extend(documents)

        #  3.切分后文档块的元数据校验(过滤不被向量数据库支持的元数据清除掉)
        clean_documents_chunks=filter_complex_metadata(final_chunks_list)

        #  4. 无效性检查（校验page_content的是否合法（不能为空））
        valid_documents_chunks=[document for document in  clean_documents_chunks if document.page_content.strip()]

        if not valid_documents_chunks:
            logger.error("切分后的文档块没有任何的内容")
            return 0

        # 5 .存储文档块到向量数据库
        total_documents_chunks=self.vector_store.add_document(valid_documents_chunks)


        # 6 .返回保存成功的文档块数
        return total_documents_chunks


if __name__ == "__main__":
    processor = IngestionProcessor()
    dir = Path(__file__).parent.parent.parent / 'data' /'crawl'
    document_path = list(dir.glob('*.md'))
    for md_file in document_path:
        processor.ingest(str(md_file),md_file.name[:-3])