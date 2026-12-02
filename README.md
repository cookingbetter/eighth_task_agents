# Учебный task-агент, день 3

Агент составляет короткий план, вызывает один инструмент и записывает шаг в trace. После observation планировщик решает следующее действие. Лимит `max_steps` считает уже выполненные действия.

## Граф

`START → intake → planner → tools → state_updater → planner → END`

- `intake` проверяет цель и кладёт её в историю. Пустая цель вызывает ошибку.
- `planner` возвращает план из нескольких шагов и либо один вызов инструмента, либо остановку.
- `tools` выполняет вызов. Ошибка инструмента остаётся observation.
- `state_updater` добавляет в trace план, действие и observation. Следующий заход planner дописывает следующее действие.

Инструменты прежние: `calculator`, `read_local_file`, `text_search`. Файлы читаются только из `examples/files`.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

В `.env` нужны ключи:

- `OPENAI_API_KEY` — живой вызов модели. Без него работают тесты на подставной модели.
- `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` — журнал прогона, включая вызовы инструментов.

Модель по умолчанию — `gpt-5.4-mini`. Её можно сменить через `OPENAI_MODEL`.

## Запуск

```bash
source .venv/bin/activate
python main.py "Найди в заметках слово Канберра и прочитай найденный файл"
python examples/run_examples.py
pytest
```

Три примера: расчёт `17 * 24`, чтение `australia.txt` и поиск с последующим чтением файла. Вывод показывает цепочку план → действие → observation → следующее действие.
