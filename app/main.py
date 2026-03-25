import asyncio
import logging

from aiogram import Router

from app.bot import create_bot, create_dispatcher
from app.config import get_settings
from app.handlers import setup_handlers
from app.llm_service import OllamaService
from app.logging_setup import setup_logging
from app.memory import SQLiteMemory

logger = logging.getLogger(__name__)


async def run() -> None:
    settings = get_settings()

    setup_logging()

    memory = SQLiteMemory(db_path=settings.sqlite_path)
    memory.init_db()

    llm_service = OllamaService(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.request_timeout,
    )

    router = Router()
    setup_handlers(
        router=router,
        memory=memory,
        llm_service=llm_service,
        max_history_messages=settings.max_history_messages,
    )

    bot = create_bot(token=settings.telegram_bot_token)
    dispatcher = create_dispatcher(router=router)

    try:
        await dispatcher.start_polling(bot)
    finally:
        await llm_service.close()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logger.info("Bot stopped by user")
