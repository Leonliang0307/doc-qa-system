from datetime import datetime
from typing import Optional
from pydantic import BaseModel


# ===== Document Schemas =====

class DocumentCreate(BaseModel):
    title: str
    content: Optional[str] = None
    category: Optional[str] = None


class DocumentUpdate(BaseModel):
    title: Optional[str] = None
    content: Optional[str] = None
    category: Optional[str] = None


class DocumentResponse(BaseModel):
    id: int
    title: str
    content: Optional[str] = None
    category: Optional[str] = None
    file_type: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class DocumentListResponse(BaseModel):
    total: int
    items: list[DocumentResponse]
    page: int
    page_size: int


# ===== QA Schemas =====

class QARequest(BaseModel):
    document_id: Optional[int] = None
    question: str


class QAResponse(BaseModel):
    id: int
    document_id: Optional[int] = None
    question: str
    answer: Optional[str] = None
    ai_model: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True
