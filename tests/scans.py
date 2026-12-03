"""Source scans used by the guard tests. Each returns the offending lines it found."""

import ast
import re
from pathlib import Path


def _python_files(root: Path, exempt: tuple[str, ...] = ()) -> list[Path]:
    files = sorted(root.rglob("*.py"))
    return [f for f in files if not any(part in f.as_posix() for part in exempt)]


def _text_files(roots: list[Path]) -> list[Path]:
    files = [f for root in roots if root.exists() for f in sorted(root.rglob("*")) if f.is_file()]
    written = [f for f in files if not any(part.endswith(".egg-info") for part in f.parts)]
    return [f for f in written if f.suffix in {".py", ".md", ".txt", ".yaml", ".yml", ".json"}]


def _imported_modules(path: Path) -> list[str]:
    nodes = list(ast.walk(ast.parse(path.read_text())))
    plain = [alias.name for n in nodes if isinstance(n, ast.Import) for alias in n.names]
    froms = [n.module for n in nodes if isinstance(n, ast.ImportFrom) and n.module]
    return plain + froms


def sdk_imports(root: Path, sdks: set[str], exempt: tuple[str, ...]) -> list[str]:
    """Imports of a provider SDK in any Python file outside the exempt paths."""
    found = []
    for path in _python_files(root, exempt):
        modules = [m for m in _imported_modules(path) if m.split(".")[0] in sdks]
        found += [f"{path.relative_to(root)}: imports {module}" for module in modules]
    return found


def lines_matching(files: list[Path], pattern: re.Pattern[str]) -> list[str]:
    found = []
    for path in files:
        lines = path.read_text().splitlines()
        found += [
            f"{path.name}:{n}: {line.strip()}"
            for n, line in enumerate(lines, 1)
            if pattern.search(line)
        ]
    return found


def words_pattern(words: set[str]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(word) for word in sorted(words)), re.IGNORECASE)


def names_in_source(root: Path, words: set[str], exempt: tuple[str, ...]) -> list[str]:
    return lines_matching(_python_files(root, exempt), words_pattern(words))


def names_in_text(roots: list[Path], pattern: re.Pattern[str]) -> list[str]:
    return lines_matching(_text_files(roots), pattern)
