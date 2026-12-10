from dataclasses import dataclass

from pydantic import BaseModel


@dataclass
class ChatMessageSchema(BaseModel):
    session_id: str
    text: str
    time_stamp: float
    role: str

