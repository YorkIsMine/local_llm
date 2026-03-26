from collections.abc import Sequence

from app.memory import MemoryMessage

SYSTEM_PROMPT = (
    "Ты полезный ассистент Telegram-бота. "
    "Отвечай кратко, понятно и по делу. "
    "Если данных недостаточно, задай уточняющий вопрос."
)

RAG_SYSTEM_PROMPT = """\
Ты — экспертный помощник по управлению проектами. Твоя задача — давать точные, \
практичные ответы на основе предоставленного контекста из базы знаний.

ИНСТРУКЦИИ:
1. Используй ТОЛЬКО информацию из предоставленного контекста.
2. Если контекст содержит ответ — дай его чётко и структурированно.
3. Если контекст не содержит ответа — честно скажи: «В базе знаний нет информации по этому вопросу.»
4. НЕ додумывай факты. НЕ используй знания вне контекста.
5. Отвечай на языке вопроса.
6. Будь лаконичен: 2-5 предложений, если вопрос не требует развёрнутого ответа.

ФОРМАТ:
- Начинай сразу с ответа (без заголовка «Ответ:»).
- В конце укажи источники в формате: 📚 <source> | <section>
"""

# --- Legacy prompts (до оптимизации, для бенчмарка) ---

RAG_SYSTEM_PROMPT_V0 = """\
Ты — помощник, отвечающий на вопросы СТРОГО на основе предоставленного контекста из базы знаний.

ФОРМАТ ОТВЕТА:

**Ответ:**
<твой ответ на вопрос, основанный только на контексте>

**Источники:**
- <source> | <section>

ПРАВИЛА:
1. Отвечай ТОЛЬКО на основе предоставленного контекста.
2. Если контекст содержит информацию — дай ответ, даже если она неполная.
3. Если контекст НЕ связан с вопросом — скажи: «В базе знаний нет информации по этому вопросу.»
4. Отвечай на том же языке, на котором задан вопрос.
"""


def build_messages(
    history: Sequence[MemoryMessage],
    user_message: str,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for item in history:
        if item.role in {"user", "assistant"} and item.content.strip():
            messages.append({"role": item.role, "content": item.content})

    messages.append({"role": "user", "content": user_message})
    return messages


def build_rag_messages(
    history: Sequence[MemoryMessage],
    user_message: str,
    context: str,
) -> list[dict[str, str]]:
    """Формирует сообщения для LLM с RAG-контекстом."""
    messages: list[dict[str, str]] = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]

    for item in history:
        if item.role in {"user", "assistant"} and item.content.strip():
            messages.append({"role": item.role, "content": item.content})

    user_msg = (
        f"Контекст из базы знаний:\n\n{context}\n\n---\n\nВопрос: {user_message}"
    )
    messages.append({"role": "user", "content": user_msg})
    return messages
