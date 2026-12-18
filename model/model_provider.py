from langchain_openai import ChatOpenAI

from config.settings import settings


#由于该项目使用多个模型，所以创建该类来管理模型
class ModelProvider:

    def llm_model(self):
        return ChatOpenAI(
            model=settings.DASHSCOPE_MODEL,
            api_key=settings.DASHSCOPE_API_KEY,
            base_url=settings.DASHSCOPE_BASE_URL,
            temperature=0
        )
    def vision_model(self):
        return ChatOpenAI(
            model=settings.VISION_MODEL,
            api_key=settings.DASHSCOPE_API_KEY,
            base_url=settings.DASHSCOPE_BASE_URL,
            temperature=0
        )
model_provider = ModelProvider()
