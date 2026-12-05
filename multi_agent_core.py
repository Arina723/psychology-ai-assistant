
from agents import (
    answer_agent,
    critic_agent,
    corrector_agent,
    judge_agent
)


def run_pipeline(question, model, progress_callback=None, use_judge=True):
    """Последовательно запускает четырёх агентов."""

    def update_progress(message):
        if progress_callback:
            progress_callback(message)

    # Этап 1. Ответчик
    update_progress("Агент-ответчик работает...")

    answer_result = answer_agent(question, model)
    answer = answer_result["answer"]

    steps = [
        {
            "name": "Агент-ответчик",
            "content": answer,
            "tool_calls": answer_result["steps"]
        }
    ]

    # Этап 2. Критик
    update_progress("Агент-критик проверяет ответ...")

    critique = critic_agent(question, answer, model)

    steps.append({
        "name": "Агент-критик",
        "content": critique
    })

    # Этап 3. Корректор
    update_progress("Агент-корректор улучшает ответ...")

    final_answer = corrector_agent(
        question,
        answer,
        critique,
        model
    )

    steps.append({
        "name": "Агент-корректор",
        "content": final_answer
    })

    # Этап 4. Судья
    judge = None

    if use_judge:
        update_progress("Агент-судья оценивает результат...")

        try:
            judge = judge_agent(
                question,
                answer,
                final_answer,
                model
            )

        except RuntimeError as error:
            judge = {
                "score": 0,
                "reason": (
                    "Судья не смог завершить оценку: "
                    + str(error)
                )
            }

        steps.append({
            "name": "Агент-судья",
            "content": judge
        })

    update_progress("Готово")

    return {
        "answer": answer,
        "critique": critique,
        "final_answer": final_answer,
        "steps": steps,
        "judge": judge
    }
