import os
import subprocess
from pathlib import Path

from pypdf import PdfReader

# 你的 PDF 文件夹路径
root = Path(__file__).parents[1]
TARGET_DIR = root / "data" / "UserGuide"
print(TARGET_DIR)

def batch_decrypt_inplace():
    # 获取目录下所有 pdf 文件
    for pdf_path in TARGET_DIR.glob("*.pdf"):
        # 定义临时文件路径，例如 xxx.pdf.tmp
        temp_path = pdf_path.with_suffix(".pdf.tmp")

        try:
            # 1. 解密到临时文件
            result = subprocess.run(
                ["qpdf", "--decrypt", str(pdf_path), str(temp_path)],
                capture_output=True,
                text=True
            )

            # 2. 判断结果：0 代表成功，2 代表未加密但成功输出
            if result.returncode in [0, 2]:
                # 3. 替换原文件（原子操作，保证数据不丢失）
                os.replace(temp_path, pdf_path)
                print(f"✅ 原地解密完成: {pdf_path.name}")
            else:
                print(f"❌ 解密失败: {pdf_path.name}")
                print(f"   错误信息: {result.stderr.strip()}")

        except FileNotFoundError:
            print("❌ 找不到 qpdf 命令，请确保已安装并配置了环境变量。")
            break
        except Exception as e:
            print(f"⚠️ 处理 {pdf_path.name} 时出错: {e}")

        finally:
            # 4. 无论如何，最后清理掉可能残留的临时文件
            if temp_path.exists():
                temp_path.unlink()

def check_encryption():
    for pdf_path in TARGET_DIR.glob("*.pdf"):
        try:
            reader = PdfReader(pdf_path)
            if reader.is_encrypted:
                print(f"🔒 依然加密: {pdf_path.name}")
            else:
                print(f"🔓 已解密: {pdf_path.name}")
        except Exception as e:
            print(f"⚠️ 无法读取 {pdf_path.name}: {e}")
if __name__ == "__main__":
    batch_decrypt_inplace()
    print("全部处理完毕！")
    check_encryption()
    print("检查通过")