

from pydantic import BaseModel


class ChatMessageSchema(BaseModel):
    session_id: str
    text: str
    role: str
    rewrite_query: str
    subject_names: list[str] | None = None
    time_stamp: float | None = None


