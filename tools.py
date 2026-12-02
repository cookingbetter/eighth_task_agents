import ast
from decimal import Decimal
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field

FILES_ROOT = Path(__file__).resolve().parent / "examples" / "files"
MAX_EXPRESSION_LENGTH = 200
MAX_FILE_CHARS = 20_000
MAX_MATCHES = 20


class CalculatorInput(BaseModel):
    expression: str = Field(description="Арифметическое выражение: числа, + - * / % и скобки.")


class CalculatorResult(BaseModel):
    expression: str
    value: str


class ReadFileInput(BaseModel):
    path: str = Field(description="Путь к текстовому файлу внутри examples/files.")


class ReadFileResult(BaseModel):
    path: str
    content: str


class TextSearchInput(BaseModel):
    query: str = Field(description="Подстрока, которую нужно найти.")
    path: str | None = Field(
        default=None,
        description="Файл внутри examples/files. Без пути ищутся все заметки.",
    )


class TextMatch(BaseModel):
    path: str
    line: int
    text: str


class TextSearchResult(BaseModel):
    query: str
    matches: list[TextMatch]


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral():
        return str(value.to_integral())
    text = format(value, "f").rstrip("0").rstrip(".")
    return text or "0"


def _evaluate(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("В выражении допускаются только числа.")
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Деление на ноль.")
            return left / right
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ZeroDivisionError("Деление на ноль.")
            return left % right
    raise ValueError("Такая операция не поддерживается.")


def _resolve_inside_root(path: str) -> Path:
    candidate = (FILES_ROOT / path).resolve()
    root = FILES_ROOT.resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError("Файл должен лежать внутри examples/files.")
    if not candidate.is_file():
        raise ValueError("Файл не найден.")
    return candidate


def _read_text(path: Path) -> str:
    content = path.read_text(encoding="utf-8")
    if len(content) > MAX_FILE_CHARS:
        raise ValueError("Файл слишком большой.")
    return content


def _search_file(path: Path, query: str) -> list[TextMatch]:
    matches: list[TextMatch] = []
    relative = path.resolve().relative_to(FILES_ROOT.resolve()).as_posix()
    for line_number, line in enumerate(_read_text(path).splitlines(), start=1):
        if query in line:
            matches.append(TextMatch(path=relative, line=line_number, text=line))
            if len(matches) >= MAX_MATCHES:
                break
    return matches


@tool(args_schema=CalculatorInput)
def calculator(expression: str) -> str:
    """Вычисляет арифметическое выражение без функций и степени."""

    cleaned = expression.strip()
    if not cleaned or len(cleaned) > MAX_EXPRESSION_LENGTH:
        raise ValueError("Выражение пустое или слишком длинное.")
    value = _evaluate(ast.parse(cleaned, mode="eval"))
    return CalculatorResult(expression=cleaned, value=_format_decimal(value)).model_dump_json()


@tool(args_schema=ReadFileInput)
def read_local_file(path: str) -> str:
    """Читает один текстовый файл из examples/files."""

    file_path = _resolve_inside_root(path)
    relative = file_path.relative_to(FILES_ROOT.resolve()).as_posix()
    return ReadFileResult(path=relative, content=_read_text(file_path)).model_dump_json()


@tool(args_schema=TextSearchInput)
def text_search(query: str, path: str | None = None) -> str:
    """Ищет подстроку в одном файле examples/files или во всех заметках."""

    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Пустой поисковый запрос.")
    if path:
        files = [_resolve_inside_root(path)]
    else:
        root = FILES_ROOT.resolve()
        files = [
            candidate
            for candidate in root.rglob("*")
            if candidate.is_file() and candidate.resolve().is_relative_to(root)
        ]
    matches: list[TextMatch] = []
    for file_path in sorted(files):
        matches.extend(_search_file(file_path, cleaned))
        if len(matches) >= MAX_MATCHES:
            matches = matches[:MAX_MATCHES]
            break
    return TextSearchResult(query=cleaned, matches=matches).model_dump_json()


TOOLS = [calculator, read_local_file, text_search]
