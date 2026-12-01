import json

from process.import_.state import ImportState, create_test_state
from services.import_.entry_service import resolve_input_file


def node_entry(state:ImportState)->ImportState:

    state = resolve_input_file(state)

    return state

if __name__ == '__main__':

    test_md_state =create_test_state(
        import_file_path="/Users/jingcenzan/PycharmProjects/PythonProject2"
                          "/backend/knowledge/data/crawl/0001-如何使用U盘安装Windows.md"
    )

    state1 = node_entry(test_md_state)

    print(f'md文件测试结果：{json.dumps(state1,indent=4,ensure_ascii=False)}')
    """
        md文件测试结果：{
          "import_file_path": "/Users/xxx/PycharmProjects/PythonProject2/backend/knowledge/data/crawl/0001-如何使用U盘安装Windows.md",
          "md_path": "/Users/xxx/PycharmProjects/PythonProject2/backend/knowledge/data/crawl/0001-如何使用U盘安装Windows.md",
          "pdf_path": null,
          "file_name": "0001-如何使用U盘安装Windows",
          "output_dir": "",
          "md_content": "",
          "is_md_flag": true,
          "is_pdf_flag": false,
          "chunks": []
        }
        
        ✅测试通过
    """

    test_pdf_state = create_test_state(
        import_file_path="/Users/jingcenzan/PycharmProjects/PythonProject2"
                         "/backend/knowledge/data/crawl/测试使用pdf.pdf"
    )

    state2 = node_entry(test_pdf_state)

    print(f'pdf文件测试结果：{json.dumps(state2, indent=4, ensure_ascii=False)}')
    """
        pdf文件测试结果：{
            "import_file_path": "/Users/xxx/PycharmProjects/PythonProject2/backend/knowledge/data/crawl/测试使用pdf.pdf",
            "md_path": null,
            "pdf_path": "/Users/xxx/PycharmProjects/PythonProject2/backend/knowledge/data/crawl/测试使用pdf.pdf",
            "file_name": "测试使用pdf",
            "output_dir": "",
            "md_content": "",
            "is_md_flag": false,
            "is_pdf_flag": true,
            "chunks": []
        }

        ✅测试通过
    """

    test_invalid_state = create_test_state(
        import_file_path="/Users/jingcenzan/PycharmProjects/PythonProject2"
                         "/backend/knowledge/data/crawl/测试使用txt.txt"
    )

    state3 = node_entry(test_invalid_state)

    print(f'非法文件测试结果：{json.dumps(state3, indent=4, ensure_ascii=False)}')

    """
        非法文件测试结果：{
            "import_file_path": "/Users/jingcenzan/PycharmProjects/PythonProject2/backend/knowledge/data/crawl/测试使用txt.txt",
            "md_path": null,
            "pdf_path": null,
            "file_name": "测试使用txt",
            "output_dir": "",
            "md_content": "",
            "is_md_flag": false,
            "is_pdf_flag": false,
            "chunks": []
        }
    """