from langchain_community.llms import Tongyi

from config.settings import settings


#由于该项目使用多个模型，所以创建该类来管理模型
class ModelProvider:

    def vision_model(self):
        return Tongyi(
            model=settings.VISION_MODEL,
            api_key=settings.API_KEY,
            base_url=settings.BASE_URL
        )


model_provider = ModelProvider()
