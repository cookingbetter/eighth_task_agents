import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import render, run_goal

GOALS = [
    "Посчитай 17 * 24 и объясни шаги",
    "Найди столицу Австралии и одну интересную деталь",
    "Составь чеклист из 3 пунктов для подготовки к созвону",
]


def main() -> None:
    for index, goal in enumerate(GOALS, start=1):
        if index > 1:
            print("\n" + "-" * 40)
        print(render(run_goal(goal)))


if __name__ == "__main__":
    main()
