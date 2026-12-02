import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import render, run_goal

GOALS = [
    "Посчитай 17 * 24",
    "Посчитай (12 + 8) * 3",
    "Прочитай australia.txt",
    "Найди в заметках слово Канберра и прочитай найденный файл",
    "Найди в заметках слово созвон",
]


def main() -> None:
    for index, goal in enumerate(GOALS, start=1):
        if index > 1:
            print("\n" + "-" * 40)
        print(render(run_goal(goal)))


if __name__ == "__main__":
    main()
