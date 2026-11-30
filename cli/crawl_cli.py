import os
import time
from services.crawler.client import KnowledgeApiClient
from services.crawler.parser import HtmlParser
from utils.text_utils import TextUtils
from config.settings import settings
from repositories.file_repository import FileRepository


def main():
    success = 0
    fail = 0

    for i in range(1, 1001):
        knowledge_dict = KnowledgeApiClient.fetch_knowledge_content(i)

        if knowledge_dict['content']:
            html_parser = HtmlParser()

            md_file_content = html_parser.parse_html_to_markdown(str(i), knowledge_dict)

            md_file_name = f"{i:04d}-{knowledge_dict['title']}"

            md_file_name = TextUtils.clean_filename(md_file_name).strip()[:20]

            FileRepository.save_file(md_file_content, f"{settings.CRAWL_OUTPUT_DIR}/{md_file_name}.md")

            success += 1
        else:
            fail += 1

    print(f"保存成功{success}个文件，失败{fail}个文件")
if __name__ == '__main__':
    main()


















































