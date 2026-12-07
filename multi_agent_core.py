from agents import answer_agent, critic_agent, corrector_agent, judge_agent


def run_pipeline(question, model, progress_callback=None, use_judge=True, stage_callback=None):
    """Последовательно запускает ответчика, критика, корректора и судью."""

    # Совместимость с app.py: callback может называться stage_callback.
    if progress_callback is None:
        progress_callback = stage_callback

    def update_progress(message):
        if progress_callback:
            progress_callback(message)

    update_progress("Агент-ответчик работает...")
    answer_result = answer_agent(question, model)
    answer = answer_result.get("answer", "")
    rag_context = answer_result.get("rag_context", "")

    steps = [{
        "name": "Агент-ответчик",
        "content": answer,
        # Сохраняем шаги поиска и инструментов. У RAG-поиска может не быть arguments.
        "tool_calls": answer_result.get("steps", []),
    }]

    update_progress("Агент-критик проверяет ответ...")
    critique = critic_agent(question, answer, model, rag_context)
    steps.append({"name": "Агент-критик", "content": critique})

    update_progress("Агент-корректор улучшает ответ...")
    final_answer = corrector_agent(
        question, answer, critique, model, rag_context
    )
    steps.append({"name": "Агент-корректор", "content": final_answer})

    judge = None
    if use_judge:
        update_progress("Агент-судья оценивает результат...")
        try:
            judge = judge_agent(question, answer, final_answer, model, rag_context)
        except RuntimeError as error:
            judge = {
                "score": 0,
                "reason": "Судья не смог завершить оценку: " + str(error),
            }
        steps.append({"name": "Агент-судья", "content": judge})

    update_progress("Готово")
    return {
        "answer": answer,
        "critique": critique,
        "final_answer": final_answer,
        "steps": steps,
        "judge": judge,
    }
