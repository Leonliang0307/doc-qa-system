import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, JSON
from app.database import Base


class Document(Base):
    """文档表：存储上传的文档元数据"""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(255), nullable=False, comment="文档标题")
    content = Column(Text, nullable=True, comment="文档原始内容/摘要")
    category = Column(String(100), nullable=True, comment="文档分类")
    file_type = Column(String(50), nullable=True, comment="文件类型: csv/pdf/txt")
    file_path = Column(String(500), nullable=True, comment="文件存储路径")
    created_at = Column(DateTime, default=datetime.datetime.utcnow, comment="上传时间")
    updated_at = Column(DateTime, default=datetime.datetime.utcnow,
                        onupdate=datetime.datetime.utcnow, comment="更新时间")

    def __repr__(self):
        return f"<Document(id={self.id}, title='{self.title}', category='{self.category}')>"


class QARecord(Base):
    """问答记录表：存储用户的提问和 AI 的回答"""
    __tablename__ = "qa_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, nullable=True, comment="关联的文档ID")
    question = Column(Text, nullable=False, comment="用户问题")
    answer = Column(Text, nullable=True, comment="AI 回答")
    ai_model = Column(String(50), default="gpt", comment="使用的模型")
    created_at = Column(DateTime, default=datetime.datetime.utcnow, comment="提问时间")

    def __repr__(self):
        return f"<QARecord(id={self.id}, question='{self.question[:30]}...')>"
