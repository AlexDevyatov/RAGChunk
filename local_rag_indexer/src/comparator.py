"""
Модуль для сравнения ответов с RAG и без RAG.
"""

import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
import json

logger = logging.getLogger(__name__)


@dataclass
class ComparisonMetrics:
    """Метрики для сравнения ответов."""
    
    # Основные метрики
    answer_length: int
    processing_time: float
    has_sources: bool
    source_count: int
    context_length: int
    
    # Качественные метрики (могут быть заполнены позже)
    relevance_score: float = 0.0
    completeness_score: float = 0.0
    accuracy_score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Преобразует метрики в словарь."""
        return asdict(self)


class AnswerComparator:
    """
    Класс для сравнения ответов с RAG и без RAG.
    """
    
    def __init__(self):
        """Инициализация компаратора."""
        logger.info("Инициализирован AnswerComparator")
    
    def compare_answers(self, 
                       rag_answer: Dict[str, Any], 
                       direct_answer: Dict[str, Any]) -> Dict[str, Any]:
        """
        Сравнивает два ответа и возвращает результаты сравнения.
        
        Args:
            rag_answer: Ответ с использованием RAG
            direct_answer: Ответ без использования RAG
            
        Returns:
            Словарь с результатами сравнения
        """
        # Извлекаем данные из ответов
        rag_metrics = self._extract_metrics(rag_answer, mode="rag")
        direct_metrics = self._extract_metrics(direct_answer, mode="direct")
        
        # Вычисляем разницы
        length_diff = rag_metrics.answer_length - direct_metrics.answer_length
        time_diff = rag_metrics.processing_time - direct_metrics.processing_time
        
        # Определяем, помог ли RAG
        rag_helped = self._determine_if_rag_helped(rag_answer, direct_answer)
        
        # Формируем результат
        comparison_result = {
            "question": rag_answer.get("question", "Неизвестный вопрос"),
            "rag_metrics": rag_metrics.to_dict(),
            "direct_metrics": direct_metrics.to_dict(),
            "differences": {
                "answer_length_difference": length_diff,
                "processing_time_difference": time_diff,
                "has_sources_difference": rag_metrics.has_sources and not direct_metrics.has_sources,
                "source_count_difference": rag_metrics.source_count - direct_metrics.source_count
            },
            "rag_effectiveness": {
                "rag_helped": rag_helped["helped"],
                "areas_helped": rag_helped["areas"],
                "areas_not_helped": rag_helped["not_helped"]
            },
            "summary": self._generate_summary(rag_metrics, direct_metrics, rag_helped)
        }
        
        return comparison_result
    
    def _extract_metrics(self, answer: Dict[str, Any], mode: str) -> ComparisonMetrics:
        """
        Извлекает метрики из ответа.
        
        Args:
            answer: Ответ в виде словаря
            mode: Режим ответа ('rag' или 'direct')
            
        Returns:
            Объект ComparisonMetrics
        """
        # Базовые метрики
        answer_length = len(answer.get("answer", ""))
        processing_time = answer.get("processing_time", 0.0)
        
        # Метрики, специфичные для RAG
        has_sources = mode == "rag" and bool(answer.get("sources"))
        source_count = len(answer.get("sources", [])) if mode == "rag" else 0
        context_length = len(answer.get("context", "")) if mode == "rag" else 0
        
        return ComparisonMetrics(
            answer_length=answer_length,
            processing_time=processing_time,
            has_sources=has_sources,
            source_count=source_count,
            context_length=context_length
        )
    
    def _determine_if_rag_helped(self, 
                                rag_answer: Dict[str, Any], 
                                direct_answer: Dict[str, Any]) -> Dict[str, Any]:
        """
        Определяет, помог ли RAG улучшить ответ.
        
        Args:
            rag_answer: Ответ с RAG
            direct_answer: Ответ без RAG
            
        Returns:
            Словарь с информацией о том, помог ли RAG
        """
        rag_text = rag_answer.get("answer", "").lower()
        direct_text = direct_answer.get("answer", "").lower()
        
        # Проверяем наличие источников в RAG
        has_sources = bool(rag_answer.get("sources"))
        
        # Простые эвристики для определения помощи RAG
        helped_areas = []
        not_helped_areas = []
        
        # 1. Проверяем наличие конкретных деталей
        if has_sources and len(rag_text) > len(direct_text) * 1.2:
            helped_areas.append("Добавлены конкретные детали и подробности")
        
        # 2. Проверяем наличие специфических терминов из источников
        sources = rag_answer.get("sources", [])
        if sources:
            # Извлекаем ключевые термины из источников
            source_terms = set()
            for source in sources[:3]:  # Берем первые 3 источника
                text = source.get("text", "").lower()
                # Простая токенизация
                terms = set(text.split()[:20])  # Берем первые 20 слов
                source_terms.update(terms)
            
            # Проверяем, есть ли эти термины в RAG-ответе
            rag_terms = set(rag_text.split())
            direct_terms = set(direct_text.split())
            
            rag_specific_terms = rag_terms.intersection(source_terms) - direct_terms
            if rag_specific_terms:
                helped_areas.append(f"Использованы специфические термины из источников: {len(rag_specific_terms)}")
        
        # 3. Проверяем структуру ответа
        rag_has_structure = any(marker in rag_text for marker in ["во-первых", "1.", "- ", "•", "**"])
        direct_has_structure = any(marker in direct_text for marker in ["во-первых", "1.", "- ", "•", "**"])
        
        if rag_has_structure and not direct_has_structure:
            helped_areas.append("Улучшена структура ответа")
        elif not rag_has_structure and direct_has_structure:
            not_helped_areas.append("Структура ответа ухудшилась")
        
        # 4. Проверяем наличие отсылок к источникам
        if has_sources and any(ref in rag_text for ref in ["источник", "документ", "файл", "[источник"]):
            helped_areas.append("Есть отсылки к источникам")
        
        # 5. Сравниваем уверенность
        rag_confidence = rag_answer.get("confidence", 0.0)
        direct_confidence = direct_answer.get("confidence", 1.0)
        
        if rag_confidence > direct_confidence:
            helped_areas.append(f"Увеличена уверенность ответа ({rag_confidence:.2f} vs {direct_confidence:.2f})")
        elif rag_confidence < direct_confidence:
            not_helped_areas.append(f"Уверенность ответа снизилась ({rag_confidence:.2f} vs {direct_confidence:.2f})")
        
        # Определяем общий результат
        helped = len(helped_areas) > len(not_helped_areas) or has_sources
        
        return {
            "helped": helped,
            "areas": helped_areas,
            "not_helped": not_helped_areas
        }
    
    def _generate_summary(self, 
                         rag_metrics: ComparisonMetrics, 
                         direct_metrics: ComparisonMetrics,
                         rag_effectiveness: Dict[str, Any]) -> str:
        """
        Генерирует текстовое резюме сравнения.
        
        Args:
            rag_metrics: Метрики RAG-ответа
            direct_metrics: Метрики прямого ответа
            rag_effectiveness: Результаты оценки эффективности RAG
            
        Returns:
            Текстовое резюме
        """
        summary_parts = []
        
        # Общая информация
        if rag_effectiveness["helped"]:
            summary_parts.append("✅ RAG помог улучшить ответ.")
        else:
            summary_parts.append("❌ RAG не оказал существенного положительного влияния на ответ.")
        
        # Конкретные области
        if rag_effectiveness["areas"]:
            summary_parts.append("Положительные аспекты RAG:")
            for area in rag_effectiveness["areas"]:
                summary_parts.append(f"  • {area}")
        
        if rag_effectiveness["not_helped"]:
            summary_parts.append("Отрицательные аспекты RAG:")
            for area in rag_effectiveness["not_helped"]:
                summary_parts.append(f"  • {area}")
        
        # Метрики
        summary_parts.append("\nМетрики сравнения:")
        summary_parts.append(f"  Длина ответа: RAG={rag_metrics.answer_length}, без RAG={direct_metrics.answer_length}")
        summary_parts.append(f"  Время обработки: RAG={rag_metrics.processing_time:.2f}с, без RAG={direct_metrics.processing_time:.2f}с")
        
        if rag_metrics.has_sources:
            summary_parts.append(f"  RAG использовал {rag_metrics.source_count} источников")
        
        return "\n".join(summary_parts)
    
    def save_comparison_to_file(self, 
                               comparison_result: Dict[str, Any], 
                               filename: str = "comparison_result.json") -> None:
        """
        Сохраняет результат сравнения в файл.
        
        Args:
            comparison_result: Результат сравнения
            filename: Имя файла для сохранения
        """
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(comparison_result, f, ensure_ascii=False, indent=2)
            logger.info(f"Результат сравнения сохранен в {filename}")
        except Exception as e:
            logger.error(f"Ошибка при сохранении результата сравнения: {e}")
    
    def print_comparison(self, comparison_result: Dict[str, Any]) -> None:
        """
        Выводит результат сравнения в консоль.
        
        Args:
            comparison_result: Результат сравнения
        """
        print("\n" + "=" * 80)
        print("СРАВНЕНИЕ ОТВЕТОВ")
        print("=" * 80)
        
        # Вопрос
        print(f"\nВопрос: {comparison_result['question']}")
        
        # Метрики
        print("\n--- МЕТРИКИ ---")
        
        rag_metrics = comparison_result['rag_metrics']
        direct_metrics = comparison_result['direct_metrics']
        
        print(f"\nRAG-ответ:")
        print(f"  Длина ответа: {rag_metrics['answer_length']} символов")
        print(f"  Время обработки: {rag_metrics['processing_time']:.2f} сек")
        print(f"  Источники: {rag_metrics['source_count']} шт")
        print(f"  Длина контекста: {rag_metrics['context_length']} символов")
        
        print(f"\nОтвет без RAG:")
        print(f"  Длина ответа: {direct_metrics['answer_length']} символов")
        print(f"  Время обработки: {direct_metrics['processing_time']:.2f} сек")
        
        # Разницы
        diffs = comparison_result['differences']
        print(f"\n--- РАЗНИЦЫ ---")
        print(f"  Разница длины ответов: {diffs['answer_length_difference']} символов")
        print(f"  Разница времени обработки: {diffs['processing_time_difference']:.2f} сек")
        print(f"  RAG имеет источники: {diffs['has_sources_difference']}")
        print(f"  Разница в количестве источников: {diffs['source_count_difference']}")
        
        # Эффективность RAG
        effectiveness = comparison_result['rag_effectiveness']
        print(f"\n--- ЭФФЕКТИВНОСТЬ RAG ---")
        print(f"  RAG помог: {'Да' if effectiveness['rag_helped'] else 'Нет'}")
        
        if effectiveness['areas']:
            print(f"  Области, где RAG помог:")
            for area in effectiveness['areas']:
                print(f"    • {area}")
        
        if effectiveness['not_helped']:
            print(f"  Области, где RAG не помог:")
            for area in effectiveness['not_helped']:
                print(f"    • {area}")
        
        # Резюме
        print(f"\n--- РЕЗЮМЕ ---")
        print(comparison_result['summary'])
        
        print("\n" + "=" * 80)


# Фабричная функция
def create_comparator() -> AnswerComparator:
    """Создает экземпляр AnswerComparator."""
    return AnswerComparator()


if __name__ == "__main__":
    # Тестирование модуля
    import sys
    
    # Настройка логирования
    logging.basicConfig(level=logging.INFO)
    
    print("=== Тестирование AnswerComparator ===\n")
    
    # Создаем тестовые данные
    test_rag_answer = {
        "question": "Что такое машинное обучение?",
        "answer": "Машинное обучение — это область искусственного интеллекта, которая изучает методы построения алгоритмов, способных обучаться на данных. Основные типы: обучение с учителем, без учителя и с подкреплением. Примеры алгоритмов: линейная регрессия, случайный лес, нейронные сети.",
        "processing_time": 2.5,
        "sources": [
            {"text": "Машинное обучение — раздел искусственного интеллекта...", "metadata": {"filename": "ai_book.pdf"}},
            {"text": "Основные типы МО: supervised, unsupervised, reinforcement...", "metadata": {"filename": "ml_guide.md"}}
        ],
        "context": "[Источник 1: ai_book.pdf, сходство: 0.85]...\n[Источник 2: ml_guide.md, сходство: 0.78]...",
        "confidence": 0.9
    }
    
    test_direct_answer = {
        "question": "Что такое машинное обучение?",
        "answer": "Машинное обучение — это область компьютерных наук, которая позволяет компьютерам обучаться на данных без явного программирования.",
        "processing_time": 1.2,
        "confidence": 0.7
    }
    
    # Создаем компаратор и сравниваем
    comparator = create_comparator()
    result = comparator.compare_answers(test_rag_answer, test_direct_answer)
    
    # Выводим результат
    comparator.print_comparison(result)
    
    # Сохраняем в файл
    comparator.save_comparison_to_file(result, "test_comparison.json")
    print("\nРезультат сохранен в test_comparison.json")