import logging
import time
from typing import Any
from bson import ObjectId
from pymongo import MongoClient
from config.settings import settings
from schemas.ChatMessageSchema import ChatMessageSchema


class MongoDBStoreRepository:
    """
    主要用于存储历史聊天记录，为了1.代词消除 2.问题重写
    """
    def __init__(self):
        try:
            mongodb_client = MongoClient(settings.MONGODB_URL)
            self.db = mongodb_client[settings.MONGO_DB_NAME]
            self.chat_collection = self.db[settings.MONGO_CHAT_COLLECTION]
            logging.info('MongoDBStoreRepository initialized')
        except Exception as e:
            logging.error(f'Failed initializing MongoDBStoreRepository: {e}')
            raise

    def get_recent_chat_message(self, session_id: str,limit: int):
        try:
            cursor = self.chat_collection.find({'session_id':session_id}).sort('time_stamp',-1).limit(limit)
            return list(cursor)
        except Exception as e:
            logging.error(f'Failed getting recent chat message:{e}')
            raise

    def save_chat_message(self, message:ChatMessageSchema,message_id:ObjectId=None):
        if message.time_stamp is None:
            message.time_stamp = time.time()
        try:
            if message_id:
                self.chat_collection.update_one(
                    filter={'_id': message_id},
                    update={'$set': dict(message)}
                )
                return message
            else:
                insert_data = self.chat_collection.insert_one(message.model_dump())
                return ObjectId(insert_data.inserted_id)
        except Exception as e:
            logging.error(f'Failed saving chat message: {e}')
            raise


