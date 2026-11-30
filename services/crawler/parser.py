from typing import Dict, Any
from utils.text_utils import TextUtils
class HtmlParser:
    """专门负责解析Html格式数据成为MarkDown格式的数据"""

    def parse_html_to_markdown(self, knowledge_no: str, html_data: Dict[str, Any]) -> str:
        """
        解析html格式成为markdown格式
        :param html_data:html格式数据
        :return:markdown格式的数据
        """
        item = []
        if knowledge_no and knowledge_no is not None:
            item.append(f"# 知识库条目:{knowledge_no}")

        title = html_data.get('title',None)
        first_category = html_data.get('firstTopicName',None)
        sub_category = html_data.get('subTopicName',None)
        question_category = html_data.get('questionCategoryName',None)
        summary = html_data.get('digest',None)
        keywords = html_data.get('keyWords',None)
        content = html_data.get('content',None)
        create_time = html_data.get('createTime',None)
        version_no = html_data.get('versionNo',None)
        if title is not None:
            item.append(f"## 标题\n{title}")
        if summary is not None:
            item.append(f"## 摘要\n{summary}")
        if first_category is not None:
            item.append(f"## 分类\n主分类:{first_category}")
        if sub_category is not None:
            item.append(f"次分类:{sub_category}")
        elif question_category is not None:
            item.append(f"次分类:{question_category}")
        if keywords is not None:
            keywords = [keyword.strip() for keyword in keywords if keyword.strip()]
            item.append(f"## 关键字\n{','.join(keywords)}")
        if content is not None:
            content = TextUtils.html_to_markdown(content)
            item.append(f"## 解决方案\n{content}")

        item.append(f"<!-- 文档主题: {title} Knowledge No: {knowledge_no} -->\n")

        return "\n\n".join(item)































