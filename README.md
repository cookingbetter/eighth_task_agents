# Учебный task-агент

Агент принимает цель, составляет план, вызывает инструменты и останавливается с финальным ответом и trace. Это один граф на LangChain, LangGraph и LangSmith, а не набор отдельных вызовов модели.

Он умеет посчитать выражение, найти фразу в локальных заметках и прочитать найденный файл. Между шагами хранит короткую рабочую память. В конце `finalize` собирает ответ из заметок и причины остановки.

## Инструменты

- `calculator` считает выражение из чисел, операций `+ - * / %` и скобок.
- `read_local_file` читает один текстовый файл. Путь задаётся внутри `examples/files`, например `australia.txt`.
- `text_search` ищет подстроку в одном файле или во всех заметках.

Заметки для демо: `examples/files/australia.txt` и `examples/files/meeting.txt`.

## Граф

```text
START → intake → planner
planner → tools → state_updater → planner
planner → finalize → END
```

- `intake` проверяет цель и записывает `done_criteria`.
- `planner` читает память и выбирает один инструмент или остановку.
- `tools` выполняет вызов. Ошибка инструмента остаётся observation и не рвёт граф.
- `state_updater` обновляет наблюдения, результаты и заметки, затем добавляет пункт trace.
- `finalize` пишет `final_answer`: факты из заметок и причину остановки. Если заметок нет, факты заменяются текстом `Фактов нет.`

## State

Общее состояние передаётся между узлами: `goal`, `messages`, `current_step`, `max_steps`, `plan`, `done`, `next_action`, `trace`, `observations`, `tool_results`, `notes`, `done_criteria`, `stop_reason`, `final_answer`.

Память ограничена пятью наблюдениями, пятью результатами и восемью заметками. Повтор успешного вызова с теми же аргументами блокируется. Одна и та же ошибка допускается один раз, третий одинаковый вызов не выполняется.

Причины остановки: `критерий выполнен`, `лимит шагов`, `повтор без прогресса`, `нет действия`.

## LangSmith

Журнал включается переменными окружения, без отдельной обёртки. При `LANGSMITH_TRACING=true` LangGraph отправляет span каждого узла в проект `LANGSMITH_PROJECT`. Тесты принудительно выключают трассировку.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

В `.env` нужны ключи:

- `OPENAI_API_KEY` — живой вызов модели. Без него работают тесты и offline-trace.
- `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` — журнал прогона.

Модель по умолчанию — `gpt-5.4-mini`. Её можно сменить через `OPENAI_MODEL`.

## Запуск

Одна цель:

```bash
source .venv/bin/activate
python main.py "Посчитай 17 * 24"
```

Пять demo-задач:

```bash
python examples/run_examples.py
```

- `Посчитай 17 * 24`
- `Посчитай (12 + 8) * 3`
- `Прочитай australia.txt`
- `Найди в заметках слово Канберра и прочитай найденный файл`
- `Найди в заметках слово созвон`

Два полных trace без вызова модели:

```bash
python examples/show_traces.py
pytest
```

## Полные trace

Вывод `python examples/show_traces.py`.

Успешный поиск и чтение файла:

```text
Цель: Найди Канберру и прочитай файл
Шаг: 2
--- 1 ---
Узел planner: Найти слово Канберра; Прочитать найденный файл; действие text_search
Узел tools: text_search; подпись {"args": {"query": "Канберра"}, "name": "text_search"}
Observation: {"query":"Канберра","matches":[{"path":"australia.txt","line":1,"text":"Столица Австралии — Канберра. Город спланирован специально как столица."}]}
Узел state_updater: Поиск Канберра найден в файлах: australia.txt
Вызовы: {"args": {"query": "Канберра"}, "name": "text_search"}
Следующее действие: read_local_file
--- 2 ---
Узел planner: Прочитать найденный файл; действие read_local_file
Узел tools: read_local_file; подпись {"args": {"path": "australia.txt"}, "name": "read_local_file"}
Observation: {"path":"australia.txt","content":"Столица Австралии — Канберра. Город спланирован специально как столица.\n"}
Узел state_updater: Поиск Канберра найден в файлах: australia.txt; Прочитан australia.txt: Столица Австралии — Канберра. Город спланирован специально как столица.
Вызовы: {"args": {"query": "Канберра"}, "name": "text_search"}; {"args": {"path": "australia.txt"}, "name": "read_local_file"}
Следующее действие: остановиться
Причина остановки: критерий выполнен
Ответ: Поиск Канберра найден в файлах: australia.txt Прочитан australia.txt: Столица Австралии — Канберра. Город спланирован специально как столица. Причина остановки: критерий выполнен
```

Ошибочное деление на ноль. Третий одинаковый вызов не выполняется:

```text
Цель: Посчитай 1 / 0
Шаг: 2
--- 1 ---
Узел planner: Делить на ноль; действие calculator
Узел tools: calculator; подпись {"args": {"expression": "1 / 0"}, "name": "calculator"}
Observation: Error: ZeroDivisionError('Деление на ноль.')
 Please fix your mistakes.
Узел state_updater: 
Вызовы: {"args": {"expression": "1 / 0"}, "name": "calculator"}
Следующее действие: calculator
--- 2 ---
Узел planner: Делить на ноль; действие calculator
Узел tools: calculator; подпись {"args": {"expression": "1 / 0"}, "name": "calculator"}
Observation: Error: ZeroDivisionError('Деление на ноль.')
 Please fix your mistakes.
Узел state_updater: 
Вызовы: {"args": {"expression": "1 / 0"}, "name": "calculator"}; {"args": {"expression": "1 / 0"}, "name": "calculator"}
Следующее действие: остановиться
Причина остановки: повтор без прогресса
Ответ: Фактов нет. Причина остановки: повтор без прогресса
```

## Ограничения

Агент умеет только три локальных инструмента. Он не ищет в интернете и не помнит прошлые запуски.

Файлы читаются только из `examples/files`. Калькулятор не считает степень. Память короткая: 5 наблюдений, 5 результатов и 8 заметок. Лимит шагов по умолчанию — 5.

`критерий выполнен` означает, что модель прислала `done=true`. Код не сверяет заметки с `done_criteria`. Финальный ответ собирается из уже записанных фактов, а не из нового текста модели.
