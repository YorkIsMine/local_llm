# Local Telegram Ollama Bot

Telegram-бот на Python, который отвечает через локальную LLM в Ollama и не использует облачные модели. История диалога хранится локально в SQLite.

## Возможности

- Обработка `/start`
- Обработка текстовых сообщений
- Ответы только через локальную модель Ollama (`/api/chat`)
- Локальная память диалога по `chat_id` в SQLite
- Использование последних сообщений истории для контекста
- Логирование и обработка ошибок недоступности Ollama

## Требования

- Python 3.11+
- Локально установленный [Ollama](https://ollama.com/)
- Telegram bot token

## Установка

1. Клонируйте/скопируйте проект и перейдите в каталог проекта:

```bash
cd local_llm
```

2. Создайте виртуальное окружение и активируйте его:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

3. Установите зависимости:

```bash
pip install -r requirements.txt
```

4. Создайте `.env` из примера:

```bash
cp .env.example .env
```

5. Заполните `.env`.

## Запуск Ollama

1. Убедитесь, что Ollama запущена:

```bash
ollama serve
```

2. Скачайте модель (пример):

```bash
ollama pull llama3
```

## Пример `.env`

```env
TELEGRAM_BOT_TOKEN=1234567890:YOUR_TELEGRAM_BOT_TOKEN
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3
SQLITE_PATH=data/bot_memory.db
MAX_HISTORY_MESSAGES=6
REQUEST_TIMEOUT=30
```

## Запуск бота

```bash
python -m app.main
```

## Структура проекта

```text
.
├─ app/
│  ├─ __init__.py
│  ├─ main.py
│  ├─ config.py
│  ├─ bot.py
│  ├─ handlers.py
│  ├─ llm_service.py
│  ├─ memory.py
│  ├─ prompts.py
│  └─ logging_setup.py
├─ data/
│  └─ .gitkeep
├─ requirements.txt
├─ .env.example
└─ README.md
```

## Возможные ошибки и проверка

1. Ошибка: локальная модель недоступна.
- Проверьте, что Ollama запущена: `ollama serve`
- Проверьте доступность API: `curl http://127.0.0.1:11434/api/tags`

2. Ошибка: модель не найдена.
- Проверьте список моделей: `ollama list`
- Скачайте нужную модель: `ollama pull llama3`
- Убедитесь, что `OLLAMA_MODEL` в `.env` совпадает с именем локальной модели

3. Бот не отвечает в Telegram.
- Проверьте корректность `TELEGRAM_BOT_TOKEN`
- Убедитесь, что приложение запущено без ошибок
- Проверьте логи в консоли
