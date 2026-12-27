"""Калібрування порогу (етап 4), порівняння CHUNK_SIZE (етап 2) і приклади відповідей (етап 5).

Запускати після step3_index.py. Результати зберігаються у results.txt."""
import config
from step2_chunk import load_documents
from step3_index import build_index, get_collection
from step4_retrieve import Retriever, best_similarity
from step5_generate import answer

# запитання і шпаргалка, у якій має бути відповідь
QUESTIONS = {
    "Як безпечно зберігати паролі користувачів?": "password-storage",
    "Як запобігти SQL-ін'єкціям?": "sql-injection",
    "Які атрибути потрібно встановити для сесійних cookie?": "session-management",
    "Які дані не можна записувати в журнали подій?": "logging",
    "Як захистити LLM-застосунок від prompt injection?": "llm-prompt-injection",
}
OTHER_QUESTIONS = ["Як зварити борщ?", "Яка столиця Австралії?", "Хто виграв чемпіонат світу з футболу 2022 року?"]
EXTRA_QUESTION = "Як захистити форму від CSRF-атаки?"  # відповідь є в доданій 9-й шпаргалці

lines = []


def log(text=""):
    print(text)
    lines.append(text)


def calibrate(retriever):
    log("Калібрування порогу: найвища схожість")
    known = {q: best_similarity(retriever.search(q)) for q in QUESTIONS}
    other = {q: best_similarity(retriever.search(q)) for q in OTHER_QUESTIONS}
    for question, value in known.items():
        log(f"  є в базі   {value:.3f}  {question}")
    for question, value in other.items():
        log(f"  стороннє   {value:.3f}  {question}")
    low, high = max(other.values()), min(known.values())
    if low < high:
        log(f"Поріг між {low:.3f} і {high:.3f}, середина: {(low + high) / 2:.2f}")
    else:
        log("Групи перекриваються, поріг не розділяє їх повністю.")
    log(f"Зараз у config.py: {config.MIN_SIMILARITY}\n")


def compare_chunk_sizes():
    log("Порівняння CHUNK_SIZE: перший знайдений фрагмент")
    old_size, old_collection = config.CHUNK_SIZE, config.COLLECTION
    for size in (500, 1500, 3000):
        config.CHUNK_SIZE, config.COLLECTION = size, f"experiment_{size}"
        count = build_index(load_documents(), reset=True)
        retriever = Retriever()
        log(f"CHUNK_SIZE={size}, чанків: {count}")
        correct = 0
        for question, doc in QUESTIONS.items():
            hit = retriever.search(question, 1)[0]
            correct += hit["metadata"]["doc"] == doc
            log(f"  {hit['similarity']:.3f}  {question} -> {hit['metadata']['doc']}: {hit['metadata']['section']}")
        log(f"  Правильна шпаргалка на першому місці: {correct} з {len(QUESTIONS)}")
        get_collection(reset=True)  # очищення тимчасової колекції
    config.CHUNK_SIZE, config.COLLECTION = old_size, old_collection
    log()


def show_answers(retriever):
    log("Приклади відповідей\n")
    for question in [*QUESTIONS, EXTRA_QUESTION, OTHER_QUESTIONS[0]]:
        result = answer(question, retriever)
        log(f"Запитання: {question}\n{result['answer']}")
        for source in result["sources"]:
            log(f"[{source['n']}] {source['title']}: {source['url']}")
        for warning in result["warnings"]:
            log(f"УВАГА: {warning}")
        log()


if __name__ == "__main__":
    main_retriever = Retriever()
    calibrate(main_retriever)
    compare_chunk_sizes()
    show_answers(main_retriever)
    (config.BASE_DIR / "results.txt").write_text("\n".join(lines), encoding="utf-8")
    print("Збережено: results.txt")
