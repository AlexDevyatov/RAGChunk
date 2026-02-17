"""
Главный скрипт для запуска агента с двумя режимами (с RAG / без RAG) и сравнением.
"""

import sys
import logging
import asyncio
from pathlib import Path

# Добавляем src в путь для импорта
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from src.agent import DualModeAgent, create_agent
    from src.comparator import AnswerComparator, create_comparator
except ImportError as e:
    print(f"Ошибка импорта: {e}")
    print("Убедитесь, что вы находитесь в корневой директории проекта.")
    sys.exit(1)


# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('agent.log', encoding='utf-8')
    ]
)

logger = logging.getLogger(__name__)


async def interactive_mode(agent: DualModeAgent, comparator: AnswerComparator):
    """Интерактивный режим работы с агентом."""
    print("\n" + "=" * 80)
    print("РЕЖИМ СРАВНЕНИЯ RAG / БЕЗ RAG")
    print("=" * 80)
    print("\nДоступные команды:")
    print("  rag <вопрос>    - Ответить с использованием RAG")
    print("  direct <вопрос> - Ответить без RAG")
    print("  compare <вопрос> - Сравнить ответы с RAG и без RAG")
    print("  status          - Показать статус агента")
    print("  quit            - Выйти")
    
    while True:
        try:
            user_input = input("\n>>> ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Выход...")
                break
                
            if user_input.lower() == 'status':
                status = agent.get_status()
                print("\nСтатус агента:")
                for key, value in status.items():
                    print(f"  {key}: {value}")
                continue
            
            # Разделяем команду и вопрос
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                print("Формат команды: <команда> <вопрос>")
                print("Пример: rag Что такое машинное обучение?")
                continue
            
            command, question = parts[0].lower(), parts[1]
            
            if command == 'rag':
                print(f"\nРежим: RAG")
                print(f"Вопрос: {question}")
                print("Обработка...")
                
                answer = await agent.answer_with_rag(question)
                
                print(f"\nОтвет (RAG):")
                print(f"  Время обработки: {answer.processing_time:.2f} сек")
                print(f"  Источников: {len(answer.sources)}")
                print(f"  Уверенность: {answer.confidence:.2f}")
                print(f"\nТекст ответа:\n{answer.answer}")
                
                if answer.sources:
                    print(f"\nИсточники:")
                    for i, source in enumerate(answer.sources, 1):
                        filename = source['metadata'].get('filename', 'Неизвестно')
                        similarity = source.get('similarity', 0)
                        print(f"  {i}. {filename} (сходство: {similarity:.3f})")
                        print(f"     Текст: {source['text'][:150]}...")
            
            elif command == 'direct':
                print(f"\nРежим: Без RAG")
                print(f"Вопрос: {question}")
                print("Обработка...")
                
                answer = await agent.answer_without_rag(question)
                
                print(f"\nОтвет (без RAG):")
                print(f"  Время обработки: {answer.processing_time:.2f} сек")
                print(f"  Уверенность: {answer.confidence:.2f}")
                print(f"\nТекст ответа:\n{answer.answer}")
            
            elif command == 'compare':
                print(f"\nРежим: Сравнение")
                print(f"Вопрос: {question}")
                print("Обработка...")
                
                # Получаем оба ответа
                comparison = await agent.compare_answers(question)
                
                # Преобразуем в словари для компаратора
                rag_dict = comparison.rag_answer.to_dict()
                direct_dict = comparison.direct_answer.to_dict()
                
                # Сравниваем
                result = comparator.compare_answers(rag_dict, direct_dict)
                
                # Выводим сравнение
                comparator.print_comparison(result)
                
                # Сохраняем в файл
                import datetime
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"comparison_{timestamp}.json"
                comparator.save_comparison_to_file(result, filename)
                print(f"Результат сравнения сохранен в {filename}")
                
                # Также выводим оба ответа полностью
                print("\n--- ПОЛНЫЕ ОТВЕТЫ ---")
                print("\nRAG-ответ:")
                print(comparison.rag_answer.answer)
                print("\nОтвет без RAG:")
                print(comparison.direct_answer.answer)
            
            else:
                print(f"Неизвестная команда: {command}")
                print("Доступные команды: rag, direct, compare, status, quit")
        
        except KeyboardInterrupt:
            print("\n\nВыход...")
            break
        except Exception as e:
            logger.error(f"Ошибка: {e}", exc_info=True)
            print(f"Ошибка: {e}")


async def batch_mode(agent: DualModeAgent, comparator: AnswerComparator, questions_file: str):
    """Пакетный режим для обработки вопросов из файла."""
    print(f"\nПакетная обработка вопросов из файла: {questions_file}")
    
    try:
        with open(questions_file, 'r', encoding='utf-8') as f:
            questions = [line.strip() for line in f if line.strip()]
    except Exception as e:
        print(f"Ошибка при чтении файла: {e}")
        return
    
    if not questions:
        print("Файл не содержит вопросов.")
        return
    
    print(f"Найдено вопросов: {len(questions)}")
    
    results = []
    
    for i, question in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] Вопрос: {question}")
        
        try:
            # Сравниваем ответы
            comparison = await agent.compare_answers(question)
            
            # Преобразуем в словари для компаратора
            rag_dict = comparison.rag_answer.to_dict()
            direct_dict = comparison.direct_answer.to_dict()
            
            # Сравниваем
            result = comparator.compare_answers(rag_dict, direct_dict)
            results.append(result)
            
            # Краткий вывод
            helped = result['rag_effectiveness']['rag_helped']
            print(f"  RAG помог: {'Да' if helped else 'Нет'}")
            print(f"  Длина ответов: RAG={result['rag_metrics']['answer_length']}, без RAG={result['direct_metrics']['answer_length']}")
            
        except Exception as e:
            print(f"  Ошибка при обработке вопроса: {e}")
            results.append({"question": question, "error": str(e)})
    
    # Сохраняем все результаты
    import json
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"batch_results_{timestamp}.json"
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nВсе результаты сохранены в {output_file}")
    except Exception as e:
        print(f"Ошибка при сохранении результатов: {e}")
    
    # Статистика
    if results and isinstance(results[0], dict) and 'rag_effectiveness' in results[0]:
        successful = [r for r in results if 'rag_effectiveness' in r]
        if successful:
            helped_count = sum(1 for r in successful if r['rag_effectiveness']['rag_helped'])
            print(f"\nСТАТИСТИКА:")
            print(f"  Всего вопросов: {len(questions)}")
            print(f"  Успешно обработано: {len(successful)}")
            print(f"  RAG помог в {helped_count} из {len(successful)} случаев ({helped_count/len(successful)*100:.1f}%)")


def main():
    """Основная функция."""
    print("\n" + "=" * 80)
    print("АГЕНТ С ДВУМЯ РЕЖИМАМИ: С RAG / БЕЗ RAG")
    print("=" * 80)
    
    # Создаем агента и компаратор
    try:
        agent = create_agent()
        comparator = create_comparator()
    except Exception as e:
        print(f"Ошибка при создании агента: {e}")
        print("\nУстранение неполадок:")
        print("1. Убедитесь, что Ollama запущен: ollama serve")
        print("2. Убедитесь, что модель llama3.2 загружена: ollama pull llama3.2")
        print("3. Убедитесь, что индекс RAG создан (запустите main.py)")
        sys.exit(1)
    
    # Проверяем аргументы командной строки
    if len(sys.argv) > 1:
        if sys.argv[1] == "--batch" and len(sys.argv) > 2:
            asyncio.run(batch_mode(agent, comparator, sys.argv[2]))
        else:
            print("Использование:")
            print("  python run_agent.py                    - Интерактивный режим")
            print("  python run_agent.py --batch файл.txt  - Пакетная обработка вопросов из файла")
    else:
        asyncio.run(interactive_mode(agent, comparator))
    
    print("\nРабота завершена.")


if __name__ == "__main__":
    main()