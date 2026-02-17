"""
Веб-приложение Local RAG Indexer.
При старте запускается индексация, затем сервер отдаёт морду для запросов.
"""

import asyncio
import logging
import os
import sys
from pathlib import Path

# Рабочая директория — каталог local_rag_indexer (для путей data/, index/)
APP_DIR = Path(__file__).resolve().parent
os.chdir(APP_DIR)
sys.path.insert(0, str(APP_DIR))

# После установки пути импортируем модуль индексации и агента
import main as indexer_main

try:
    from src.agent import create_agent
except ImportError:
    create_agent = None

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_indexing() -> bool:
    """Запуск индексации документов (блокирующий вызов)."""
    try:
        return indexer_main.main(overwrite=True)
    except Exception as e:
        logger.exception("Ошибка при индексации: %s", e)
        return False


app = FastAPI(title="Local RAG Indexer", description="Веб-морда для запросов по индексу")

# Статика (index.html)
STATIC_DIR = APP_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class QueryRequest(BaseModel):
    query: str


@app.get("/")
async def index_page():
    """Главная страница — отдаём index.html."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="static/index.html не найден")
    return FileResponse(index_path)


def _get_agent():
    """Создаёт агента или пробрасывает HTTPException."""
    if create_agent is None:
        raise HTTPException(
            status_code=503,
            detail="Модуль агента недоступен. Проверьте установку зависимостей.",
        )
    try:
        return create_agent(rag_index_dir="index")
    except Exception as e:
        logger.exception("Ошибка создания агента: %s", e)
        detail = str(e).strip() or "Индекс недоступен или не задан DEEPSEEK_API_KEY. Убедитесь, что индекс создан (запустите индексацию) и установите openai: pip install openai."
        raise HTTPException(status_code=503, detail=detail)


@app.post("/api/query")
async def api_query(request: QueryRequest):
    """Обработка запроса: RAG-ответ агента."""
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Запрос не может быть пустым")

    agent = _get_agent()
    try:
        answer = await agent.answer_with_rag(query)
        return {
            "answer": answer.answer,
            "context": getattr(answer, "context", None),
            "sources": answer.sources or [],
            "processing_time": getattr(answer, "processing_time", None),
            "mode": getattr(answer, "mode", "rag"),
        }
    except Exception as e:
        logger.exception("Ошибка при ответе агента: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка при формировании ответа: {e!s}",
        )


@app.post("/api/compare")
async def api_compare(request: QueryRequest):
    """Запрос с сравнением: ответ с RAG и ответ только от LLM (без RAG)."""
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Запрос не может быть пустым")

    agent = _get_agent()
    try:
        comparison = await agent.compare_answers(query)
        rag = comparison.rag_answer
        direct = comparison.direct_answer
        return {
            "question": comparison.question,
            "rag": {
                "answer": rag.answer,
                "context": getattr(rag, "context", None),
                "sources": rag.sources or [],
                "processing_time": getattr(rag, "processing_time", None),
            },
            "direct": {
                "answer": direct.answer,
                "processing_time": getattr(direct, "processing_time", None),
            },
        }
    except Exception as e:
        logger.exception("Ошибка при сравнении ответов: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка при сравнении: {e!s}",
        )


def start_server(skip_index: bool = False):
    """Запуск веб-сервера. Если skip_index=False, перед стартом выполняется индексация."""
    import uvicorn

    if not skip_index:
        logger.info("Запуск индексации документов...")
        if not run_indexing():
            logger.warning("Индексация завершилась с ошибками. Сервер будет запущен, но запросы могут не работать.")
        else:
            logger.info("Индексация успешно завершена.")
    else:
        logger.info("Запуск сервера без индексации (рестарт).")

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Local RAG Indexer — веб-сервер для запросов по индексу.")
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="Запустить только сервер, без повторной индексации (рестарт).",
    )
    args = parser.parse_args()
    start_server(skip_index=args.no_index)
