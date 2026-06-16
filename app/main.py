import os
import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException, Query, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from sqlalchemy.orm import Session

from app.database import engine, get_db, Base
from app.models import Document, QARecord
from app.schemas import (
    DocumentCreate, DocumentUpdate, DocumentResponse, DocumentListResponse,
    QARequest, QAResponse,
)

# ===== 加载环境变量 =====
load_dotenv()

# ===== 启动时自动建表 =====
Base.metadata.create_all(bind=engine)

app = FastAPI(title="智能文档问答系统", version="1.0.0")

# ===== 挂载静态资源（CSS/JS） =====
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", tags=["页面"])
def index():
    """首页"""
    return FileResponse(str(STATIC_DIR / "index.html"))

# ===== AI 客户端（从 .env 读取配置） =====
AI_API_KEY = os.getenv("AI_API_KEY")
AI_API_BASE = os.getenv("AI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
AI_MODEL = os.getenv("AI_MODEL", "qwen-turbo")

# API Key 为空时不影响启动，调用 /api/ask 时会报错提示
ai_client = OpenAI(api_key=AI_API_KEY, base_url=AI_API_BASE) if AI_API_KEY else None


# ======================================================================
#  文档 CRUD
# ======================================================================

@app.post("/api/documents", response_model=DocumentResponse, tags=["文档"])
def create_document(doc: DocumentCreate, db: Session = Depends(get_db)):
    """创建文档"""
    db_doc = Document(**doc.model_dump())
    db.add(db_doc)
    db.commit()
    db.refresh(db_doc)
    return db_doc


@app.get("/api/documents", response_model=DocumentListResponse, tags=["文档"])
def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """分页查询文档列表，支持按分类和关键词搜索"""
    query = db.query(Document)

    if category:
        query = query.filter(Document.category == category)
    if keyword:
        query = query.filter(
            Document.title.like(f"%{keyword}%")
            | Document.content.like(f"%{keyword}%")
        )

    total = query.count()
    items = query.order_by(Document.created_at.desc()) \
                 .offset((page - 1) * page_size) \
                 .limit(page_size) \
                 .all()

    return DocumentListResponse(total=total, items=items, page=page, page_size=page_size)


@app.get("/api/documents/{doc_id}", response_model=DocumentResponse, tags=["文档"])
def get_document(doc_id: int, db: Session = Depends(get_db)):
    """获取单个文档详情"""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    return doc


@app.put("/api/documents/{doc_id}", response_model=DocumentResponse, tags=["文档"])
def update_document(doc_id: int, doc_update: DocumentUpdate, db: Session = Depends(get_db)):
    """更新文档信息"""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")

    update_data = doc_update.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(doc, key, value)
    doc.updated_at = datetime.datetime.utcnow()

    db.commit()
    db.refresh(doc)
    return doc


@app.delete("/api/documents/{doc_id}", tags=["文档"])
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    """删除文档"""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    db.delete(doc)
    db.commit()
    return {"message": "删除成功", "id": doc_id}


# ======================================================================
#  文件上传 + ETL 清洗（Day 2 核心）
# ======================================================================

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/api/upload", response_model=DocumentResponse, tags=["ETL"])
async def upload_file(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """上传 CSV/Excel 文件，Pandas 清洗后入库"""
    # 1. 保存文件
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    # 2. 判断文件类型
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""

    # 3. Pandas 清洗 + 生成数据摘要 + 预分析
    cleaned_text = ""
    summary = ""
    if ext == "csv":
        df = pd.read_csv(file_path)
        df = df.dropna(how="all")
        df = df.drop_duplicates()
        # 基础统计摘要
        numeric_cols = df.select_dtypes(include=["number"]).columns
        summary_parts = [
            f"- 数据总行数：{len(df)}",
            f"- 数据列数：{len(df.columns)}",
            f"- 列名：{', '.join(df.columns.tolist())}",
        ]
        for col in numeric_cols[:6]:
            summary_parts.append(f"- {col}：最小值={df[col].min():.2f}，最大值={df[col].max():.2f}，平均值={df[col].mean():.2f}")
        summary = "\n".join(summary_parts)

        # 预分析：按行业汇总 AI 替代风险
        insights = []
        if "Industry" in df.columns and "AI_Replacement_Risk" in df.columns:
            industry_risk = df.groupby("Industry")["AI_Replacement_Risk"].mean().sort_values(ascending=False)
            insights.append("【各行业平均AI替代风险（从高到低）】")
            for ind, risk in industry_risk.items():
                insights.append(f"  {ind}：{risk:.3f}")
        if "Job_Title" in df.columns and "AI_Replacement_Risk" in df.columns:
            top_jobs = df.groupby("Job_Title")["AI_Replacement_Risk"].mean().sort_values(ascending=False).head(5)
            insights.append("【AI替代风险最高的5个岗位】")
            for job, risk in top_jobs.items():
                insights.append(f"  {job}：{risk:.3f}")
        if "Country" in df.columns and "Average_Salary_USD" in df.columns:
            top_countries = df.groupby("Country")["Average_Salary_USD"].mean().sort_values(ascending=False).head(5)
            insights.append("【平均薪资最高的5个国家】")
            for c, s in top_countries.items():
                insights.append(f"  {c}：${s:.0f}")
        if "Job_Title" in df.columns and "Future_Demand_Score" in df.columns:
            top_demand = df.groupby("Job_Title")["Future_Demand_Score"].mean().sort_values(ascending=False).head(5)
            insights.append("【未来需求评分最高的5个岗位】")
            for job, score in top_demand.items():
                insights.append(f"  {job}：{score:.3f}")

        pre_analysis = "\n".join(insights) if insights else ""
        cleaned_text = f"【数据摘要】\n{summary}\n\n【预分析结果】\n{pre_analysis}\n\n【前5行示例】\n{df.head(5).to_string(index=False)}"
    elif ext in ("xls", "xlsx"):
        df = pd.read_excel(file_path)
        df = df.dropna(how="all")
        df = df.drop_duplicates()
        numeric_cols = df.select_dtypes(include=["number"]).columns
        summary_parts = [
            f"- 数据总行数：{len(df)}",
            f"- 数据列数：{len(df.columns)}",
            f"- 列名：{', '.join(df.columns.tolist())}",
        ]
        for col in numeric_cols[:6]:
            summary_parts.append(f"- {col}：最小值={df[col].min():.2f}，最大值={df[col].max():.2f}，平均值={df[col].mean():.2f}")
        summary = "\n".join(summary_parts)
        # 预分析
        insights = []
        if "Industry" in df.columns and "AI_Replacement_Risk" in df.columns:
            industry_risk = df.groupby("Industry")["AI_Replacement_Risk"].mean().sort_values(ascending=False)
            insights.append("【各行业平均AI替代风险（从高到低）】")
            for ind, risk in industry_risk.items():
                insights.append(f"  {ind}：{risk:.3f}")
        pre_analysis = "\n".join(insights) if insights else ""
        cleaned_text = f"【数据摘要】\n{summary}\n\n【预分析结果】\n{pre_analysis}\n\n【前5行示例】\n{df.head(5).to_string(index=False)}"
    else:
        cleaned_text = content.decode("utf-8", errors="ignore")

    # 4. 入库
    doc = Document(
        title=file.filename,
        content=cleaned_text[:5000],  # 摘要+5行示例，5000字足够
        file_type=ext,
        file_path=file_path,
        category="上传文件",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    return doc


# ======================================================================
#  AI 智能问答（Day 2 核心）
# ======================================================================

@app.post("/api/ask", response_model=QAResponse, tags=["AI问答"])
def ask_question(qa: QARequest, db: Session = Depends(get_db)):
    """用户提问 → 检索文档上下文 → 调大模型 → 返回回答"""
    # 1. 检查 API Key 是否已配置
    if not ai_client:
        raise HTTPException(
            status_code=400,
            detail="请先在 .env 文件中配置 AI_API_KEY（通义千问 API Key）"
        )

    # 2. 检索文档作为上下文
    context = ""
    if qa.document_id:
        doc = db.query(Document).filter(Document.id == qa.document_id).first()
        if doc and doc.content:
            context = doc.content[:5000]

    # 3. 调用大模型 API
    try:
        messages = [
            {"role": "system", "content": "你是一个智能文档问答助手。基于用户提供的上下文内容回答问题，如果上下文不足以回答，如实告知。"},
        ]
        if context:
            messages.append({"role": "user", "content": f"以下是文档内容：\n{context}\n\n请基于上述内容回答：{qa.question}"})
        else:
            messages.append({"role": "user", "content": qa.question})

        resp = ai_client.chat.completions.create(
            model=AI_MODEL,
            messages=messages,
        )
        answer = resp.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI 调用失败：{str(e)}")

    # 4. 保存问答记录
    record = QARecord(
        document_id=qa.document_id,
        question=qa.question,
        answer=answer,
        ai_model=AI_MODEL,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return record


@app.get("/api/qa/history", tags=["AI问答"])
def list_qa_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """查看问答历史"""
    query = db.query(QARecord).order_by(QARecord.created_at.desc())
    total = query.count()
    items = query.offset((page - 1) * page_size).limit(page_size).all()
    return {"total": total, "items": items, "page": page, "page_size": page_size}


# ======================================================================
#  健康检查
# ======================================================================

@app.get("/health", tags=["系统"])
def health_check():
    return {"status": "ok", "time": datetime.datetime.now().isoformat()}
