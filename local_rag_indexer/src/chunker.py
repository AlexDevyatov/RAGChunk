"""
Модуль для разбиения текста на смысловые чанки.
Использует RecursiveCharacterTextSplitter из LangChain.
"""

import logging
from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def create_text_splitter(chunk_size: int = 500, chunk_overlap: int = 50) -> RecursiveCharacterTextSplitter:
    """
    Создаёт и настраивает текстовый сплиттер.
    
    Args:
        chunk_size: Максимальный размер чанка в символах
        chunk_overlap: Перекрытие между соседними чанками
        
    Returns:
        Настроенный экземпляр RecursiveCharacterTextSplitter
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        keep_separator=True
    )


def split_document(document: Dict[str, Any], 
                   text_splitter: RecursiveCharacterTextSplitter) -> List[Dict[str, Any]]:
    """
    Разбивает один документ на чанки.
    
    Args:
        document: Документ в формате {'content': текст, 'metadata': метаданные}
        text_splitter: Настроенный текстовый сплиттер
        
    Returns:
        Список чанков с метаданными
    """
    content = document["content"]
    metadata = document["metadata"].copy()  # Копируем, чтобы не изменять оригинал
    
    # Разбиваем текст на чанки
    chunks = text_splitter.split_text(content)
    
    # Создаём список чанков с метаданными
    chunk_documents = []
    
    for i, chunk_text in enumerate(chunks):
        # Создаём метаданные для чанка
        chunk_metadata = metadata.copy()
        chunk_metadata.update({
            "chunk_id": i,
            "total_chunks": len(chunks),
            "chunk_size": len(chunk_text),
            "is_chunk": True
        })
        
        chunk_documents.append({
            "content": chunk_text,
            "metadata": chunk_metadata
        })
    
    return chunk_documents


def split_documents(documents: List[Dict[str, Any]], 
                    chunk_size: int = 500, 
                    chunk_overlap: int = 50) -> List[Dict[str, Any]]:
    """
    Разбивает все документы на чанки.
    
    Args:
        documents: Список документов
        chunk_size: Размер чанка
        chunk_overlap: Перекрытие чанков
        
    Returns:
        Список всех чанков
    """
    if not documents:
        logger.warning("Нет документов для разбиения")
        return []
    
    # Создаём сплиттер
    text_splitter = create_text_splitter(chunk_size, chunk_overlap)
    
    all_chunks = []
    total_original_docs = len(documents)
    
    logger.info(f"Начинаем разбиение {total_original_docs} документов на чанки...")
    
    for doc_idx, document in enumerate(documents, 1):
        try:
            chunks = split_document(document, text_splitter)
            all_chunks.extend(chunks)
            
            if doc_idx % 10 == 0 or doc_idx == total_original_docs:
                logger.info(f"Обработано {doc_idx}/{total_original_docs} документов, создано {len(all_chunks)} чанков")
                
        except Exception as e:
            filename = document.get("metadata", {}).get("filename", "unknown")
            logger.error(f"Ошибка при разбиении документа {filename}: {e}")
    
    logger.info(f"Всего создано {len(all_chunks)} чанков из {total_original_docs} документов")
    
    # Анализ статистики
    if all_chunks:
        avg_chunk_size = sum(len(chunk["content"]) for chunk in all_chunks) / len(all_chunks)
        min_chunk_size = min(len(chunk["content"]) for chunk in all_chunks)
        max_chunk_size = max(len(chunk["content"]) for chunk in all_chunks)
        
        logger.info(f"Статистика чанков:")
        logger.info(f"  Средний размер: {avg_chunk_size:.1f} символов")
        logger.info(f"  Минимальный размер: {min_chunk_size} символов")
        logger.info(f"  Максимальный размер: {max_chunk_size} символов")
        
        # Проверяем, нет ли слишком больших чанков
        oversized_chunks = [c for c in all_chunks if len(c["content"]) > chunk_size * 1.5]
        if oversized_chunks:
            logger.warning(f"Найдено {len(oversized_chunks)} чанков, значительно превышающих chunk_size")
    
    return all_chunks


def validate_chunks(chunks: List[Dict[str, Any]], 
                    min_chunk_size: int = 10,
                    max_chunk_size: int = 2000) -> List[Dict[str, Any]]:
    """
    Проверяет и фильтрует чанки по размеру.
    
    Args:
        chunks: Список чанков
        min_chunk_size: Минимальный допустимый размер чанка
        max_chunk_size: Максимальный допустимый размер чанка
        
    Returns:
        Отфильтрованный список чанков
    """
    if not chunks:
        return []
    
    valid_chunks = []
    removed_count = 0
    
    for chunk in chunks:
        chunk_text = chunk["content"]
        chunk_len = len(chunk_text)
        
        if chunk_len < min_chunk_size:
            logger.debug(f"Пропущен слишком короткий чанк: {chunk_len} символов")
            removed_count += 1
            continue
            
        if chunk_len > max_chunk_size:
            logger.warning(f"Пропущен слишком длинный чанк: {chunk_len} символов")
            removed_count += 1
            continue
            
        # Проверяем, что чанк содержит осмысленный текст
        if not has_meaningful_text(chunk_text):
            logger.debug(f"Пропущен чанк без осмысленного текста")
            removed_count += 1
            continue
            
        valid_chunks.append(chunk)
    
    if removed_count > 0:
        logger.info(f"Удалено {removed_count} невалидных чанков, осталось {len(valid_chunks)}")
    
    return valid_chunks


def has_meaningful_text(text: str) -> bool:
    """
    Проверяет, содержит ли текст осмысленное содержание.
    
    Args:
        text: Текст для проверки
        
    Returns:
        True если текст содержит осмысленное содержание
    """
    # Удаляем пробелы и переносы строк
    cleaned = text.strip()
    
    if not cleaned:
        return False
    
    # Проверяем, что есть хотя бы одно слово из 3+ букв
    words = cleaned.split()
    meaningful_words = [w for w in words if len(w) >= 3 and any(c.isalpha() for c in w)]
    
    return len(meaningful_words) >= 1


if __name__ == "__main__":
    # Тестирование модуля
    import sys
    
    # Настройка логирования
    logging.basicConfig(level=logging.INFO)
    
    # Создаём тестовый документ
    test_document = {
        "content": "Это тестовый документ. Он содержит несколько предложений. "
                   "Каждое предложение должно быть разбито на чанки правильно. "
                   "Мы проверяем работу chunker модуля. "
                   "Это важно для корректной работы всей системы RAG. "
                   "Чанки должны иметь перекрытие для сохранения контекста." * 5,
        "metadata": {
            "source": "test.txt",
            "filename": "test.txt",
            "extension": ".txt"
        }
    }
    
    try:
        # Разбиваем на чанки
        chunks = split_documents([test_document], chunk_size=100, chunk_overlap=20)
        
        print(f"Создано чанков: {len(chunks)}")
        
        for i, chunk in enumerate(chunks[:5]):  # Показываем первые 5 чанков
            print(f"\nЧанк {i+1}:")
            print(f"  Размер: {len(chunk['content'])} символов")
            print(f"  Текст: {chunk['content'][:100]}...")
            print(f"  Метаданные: chunk_id={chunk['metadata'].get('chunk_id')}")
            
    except Exception as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        sys.exit(1)"