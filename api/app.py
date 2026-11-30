import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
import uvicorn
from fastapi import FastAPI

from api.router import router


def create_app() -> FastAPI:

    app = FastAPI()

    app.include_router(router=router)

    return app

if __name__ == "__main__":
    try:
        uvicorn.run(app=create_app(), host="localhost", port=8001)
        logger.info('uvicorn started.')
    except Exception as e:
        logger.error(e)
        print("uvicorn failed")
