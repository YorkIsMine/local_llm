"""
Бенчмарк: сравнение качества и скорости LLM до и после оптимизации.

Запуск:
    python benchmark.py

Требует запущенный Ollama с моделью из .env (по умолчанию qwen3:8b).
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from app.config import get_settings
from app.prompts import RAG_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT_V0

# --- Тестовые вопросы (RAG-контекст из книги «Deadline») ---

TEST_CONTEXT = """\
[Источник: Том-ДеМарко-Deadline | Секция: Глава 5]
Мистер Томпкинс понял, что главное в управлении проектами — это люди, а не процессы. \
Без правильных людей никакая методология не поможет. Он записал в блокнот: \
«Управление проектом — это управление людьми. Людей нельзя ускорить, \
как нельзя ускорить беременность, наняв девять женщин.»

[Источник: Том-ДеМарко-Deadline | Секция: Глава 8]
Закон Брукса гласит: добавление людей к запаздывающему проекту задерживает его ещё больше. \
Новые сотрудники тратят время опытных на обучение, а не на продуктивную работу. \
Коммуникационные каналы растут квадратично: N*(N-1)/2.

[Источник: Том-ДеМарко-Deadline | Секция: Глава 12]
Давление и сверхурочные не ускоряют проект. Усталые разработчики допускают больше ошибок, \
которые потом стоят дороже, чем сэкономленное время. Оптимальная продуктивность — \
при 40-часовой рабочей неделе.
"""

TEST_QUESTIONS = [
    "Что самое важное в управлении проектами по мнению Томпкинса?",
    "Что такое закон Брукса и почему он работает?",
    "Помогают ли сверхурочные ускорить проект?",
    "Какую аналогию использует Томпкинс для объяснения управления людьми?",
    "Сколько коммуникационных каналов в команде из 10 человек?",
]


@dataclass
class BenchmarkResult:
    config_name: str
    question: str
    answer: str
    total_duration_s: float
    eval_count: int
    tokens_per_second: float
    prompt_tokens: int


@dataclass
class ConfigProfile:
    name: str
    system_prompt: str
    options: dict


def _default_profiles(settings) -> list[ConfigProfile]:
    """Два профиля: до оптимизации (v0) и после (v1)."""
    return [
        ConfigProfile(
            name="v0_baseline",
            system_prompt=RAG_SYSTEM_PROMPT_V0,
            options={
                "temperature": 0.7,
                "num_predict": 2048,
                "num_ctx": 4096,
                "top_p": 0.95,
                "top_k": 50,
                "repeat_penalty": 1.0,
            },
        ),
        ConfigProfile(
            name="v1_optimized",
            system_prompt=RAG_SYSTEM_PROMPT,
            options={
                "temperature": settings.temperature,
                "num_predict": settings.max_tokens,
                "num_ctx": settings.num_ctx,
                "top_p": settings.top_p,
                "top_k": settings.top_k,
                "repeat_penalty": settings.repeat_penalty,
            },
        ),
    ]


async def run_single_query(
    client: httpx.AsyncClient,
    model: str,
    profile: ConfigProfile,
    question: str,
    context: str,
) -> BenchmarkResult:
    """Отправляет один запрос к Ollama и собирает метрики."""
    messages = [
        {"role": "system", "content": profile.system_prompt},
        {
            "role": "user",
            "content": f"Контекст из базы знаний:\n\n{context}\n\n---\n\nВопрос: {question}",
        },
    ]

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": profile.options,
    }

    t0 = time.perf_counter()
    resp = await client.post("/api/chat", json=payload)
    wall_time = time.perf_counter() - t0

    resp.raise_for_status()
    data = resp.json()

    content = data.get("message", {}).get("content", "")
    total_dur = data.get("total_duration", 0) / 1e9
    eval_count = data.get("eval_count", 0)
    eval_dur = data.get("eval_duration", 0) / 1e9
    prompt_tokens = data.get("prompt_eval_count", 0)

    tps = eval_count / eval_dur if eval_dur > 0 else 0.0

    return BenchmarkResult(
        config_name=profile.name,
        question=question,
        answer=content.strip(),
        total_duration_s=total_dur or wall_time,
        eval_count=eval_count,
        tokens_per_second=tps,
        prompt_tokens=prompt_tokens,
    )


async def run_benchmark() -> None:
    settings = get_settings()
    model = settings.ollama_model
    profiles = _default_profiles(settings)

    print(f"{'=' * 70}")
    print(f"BENCHMARK: модель {model}")
    print(f"Вопросов: {len(TEST_QUESTIONS)} | Профилей: {len(profiles)}")
    print(f"{'=' * 70}\n")

    all_results: list[BenchmarkResult] = []

    async with httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=httpx.Timeout(300, read=300),
    ) as client:
        for profile in profiles:
            print(f"\n--- Профиль: {profile.name} ---")
            print(f"  temperature={profile.options['temperature']}, "
                  f"num_predict={profile.options['num_predict']}, "
                  f"num_ctx={profile.options['num_ctx']}, "
                  f"top_p={profile.options['top_p']}, "
                  f"top_k={profile.options['top_k']}, "
                  f"repeat_penalty={profile.options['repeat_penalty']}")
            print()

            for i, question in enumerate(TEST_QUESTIONS, 1):
                print(f"  [{i}/{len(TEST_QUESTIONS)}] {question[:60]}...")
                result = await run_single_query(
                    client, model, profile, question, TEST_CONTEXT
                )
                all_results.append(result)
                print(
                    f"    → {result.eval_count} tok, "
                    f"{result.tokens_per_second:.1f} tok/s, "
                    f"{result.total_duration_s:.2f}s"
                )

    # --- Сводка ---
    print(f"\n{'=' * 70}")
    print("СВОДКА РЕЗУЛЬТАТОВ")
    print(f"{'=' * 70}\n")

    for profile in profiles:
        results = [r for r in all_results if r.config_name == profile.name]
        avg_tps = sum(r.tokens_per_second for r in results) / len(results)
        avg_dur = sum(r.total_duration_s for r in results) / len(results)
        avg_tokens = sum(r.eval_count for r in results) / len(results)
        avg_prompt = sum(r.prompt_tokens for r in results) / len(results)

        print(f"[{profile.name}]")
        print(f"  Средняя скорость:     {avg_tps:.1f} tok/s")
        print(f"  Среднее время ответа: {avg_dur:.2f} s")
        print(f"  Средние токены ответа: {avg_tokens:.0f}")
        print(f"  Средние токены промпта: {avg_prompt:.0f}")
        print()

    # --- Сравнение ответов ---
    print(f"\n{'=' * 70}")
    print("СРАВНЕНИЕ ОТВЕТОВ")
    print(f"{'=' * 70}\n")

    for question in TEST_QUESTIONS:
        print(f"Q: {question}\n")
        for profile in profiles:
            result = next(
                r for r in all_results
                if r.config_name == profile.name and r.question == question
            )
            answer_preview = result.answer[:300].replace("\n", " ")
            print(f"  [{profile.name}] ({result.eval_count} tok, {result.total_duration_s:.1f}s):")
            print(f"    {answer_preview}")
            print()
        print("-" * 50)

    # --- Сохранение в JSON ---
    output_path = Path("data/benchmark_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            [asdict(r) for r in all_results],
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nРезультаты сохранены в {output_path}")


if __name__ == "__main__":
    asyncio.run(run_benchmark())
