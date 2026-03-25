import asyncio
import contextlib
import logging

from aiogram import F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import CommandStart
from aiogram.types import Message

from app.llm_service import LLMResponse, OllamaService, OllamaServiceError
from app.memory import SQLiteMemory
from app.prompts import build_messages

logger = logging.getLogger(__name__)

UNAVAILABLE_MESSAGE = (
    "Локальная модель сейчас недоступна. Проверьте, что Ollama запущена и модель загружена."
)
LOADING_FRAMES = [
    "⏳ Запрос обрабатывается.",
    "⏳ Запрос обрабатывается..",
    "⏳ Запрос обрабатывается...",
]


def setup_handlers(
    router: Router,
    memory: SQLiteMemory,
    llm_service: OllamaService,
    max_history_messages: int,
) -> None:
    @router.message(CommandStart())
    async def start_handler(message: Message) -> None:
        await message.answer(
            "Это Telegram-бот на локальной LLM через Ollama.\n"
            "Он не использует облачные модели.\n"
            "Минимальная история диалога сохраняется локально в SQLite."
        )

    @router.message(F.text)
    async def text_handler(message: Message) -> None:
        user_text = (message.text or "").strip()
        if not user_text:
            await message.answer("Отправьте непустое текстовое сообщение.")
            return

        chat_id = message.chat.id
        history = memory.get_recent_messages(chat_id=chat_id, limit=max_history_messages)
        memory.save_message(chat_id=chat_id, role="user", content=user_text)

        llm_messages = build_messages(history=history, user_message=user_text)
        status_message = await message.answer("⏳ Запрос обрабатывается")
        stop_loading = asyncio.Event()
        loading_task = asyncio.create_task(_animate_loading(status_message, stop_loading))

        try:
            llm_response = await llm_service.chat(messages=llm_messages)
        except OllamaServiceError:
            logger.exception("Failed to get response from local model")
            stop_loading.set()
            with contextlib.suppress(Exception):
                await loading_task
            try:
                await status_message.edit_text(UNAVAILABLE_MESSAGE)
            except TelegramBadRequest:
                await message.answer(UNAVAILABLE_MESSAGE)
            return

        stop_loading.set()
        with contextlib.suppress(Exception):
            await loading_task

        memory.save_message(chat_id=chat_id, role="assistant", content=llm_response.content)
        final_text = _format_final_message(llm_response)
        try:
            await status_message.edit_text(final_text)
        except TelegramBadRequest:
            await message.answer(final_text)

    @router.message(~F.text)
    async def unsupported_message_handler(message: Message) -> None:
        await message.answer("Сейчас поддерживаются только текстовые сообщения.")


async def _animate_loading(status_message: Message, stop_event: asyncio.Event) -> None:
    frame_index = 0
    while not stop_event.is_set():
        with contextlib.suppress(TelegramBadRequest):
            await status_message.edit_text(LOADING_FRAMES[frame_index % len(LOADING_FRAMES)])
        frame_index += 1
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=0.9)
        except asyncio.TimeoutError:
            pass


def _format_final_message(llm_response: LLMResponse) -> str:
    stats = _format_speed_stats(llm_response)
    return f"{llm_response.content}\n\n{stats}"


def _format_speed_stats(llm_response: LLMResponse) -> str:
    lines: list[str] = []
    if llm_response.total_duration_seconds is not None:
        lines.append(f"⏱ Время обработки: {llm_response.total_duration_seconds:.2f} с")
    if llm_response.tokens_per_second is not None:
        lines.append(f"⚡ Скорость генерации: {llm_response.tokens_per_second:.1f} ток/с")
    elif llm_response.eval_count is not None and llm_response.eval_duration_seconds is not None:
        lines.append(
            f"⚡ Сгенерировано: {llm_response.eval_count} токенов за "
            f"{llm_response.eval_duration_seconds:.2f} с"
        )
    if not lines:
        lines.append("⚡ Скорость генерации: нет данных от модели")
    return "\n".join(lines)
