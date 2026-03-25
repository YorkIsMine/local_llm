from collections.abc import Sequence

from app.memory import MemoryMessage

SYSTEM_PROMPT = (
    "Ты полезный ассистент Telegram-бота. "
    "Отвечай кратко, понятно и по делу. "
    "Если данных недостаточно, задай уточняющий вопрос."
)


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
