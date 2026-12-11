from dataclasses import dataclass

from pydantic import BaseModel


@dataclass
class ChatMessageSchema(BaseModel):
    session_id: str
    text: str
    role: str
    subject_names: list[str]
    rewrite_query: str
    time_stamp: float | None = None


