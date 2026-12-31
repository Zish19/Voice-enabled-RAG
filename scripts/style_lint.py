import os
import re
import sys
from pathlib import Path

BANNED_PHRASES = [
    r"\bdelve\b",
    r"\bseamless\b",
    r"\bseamlessly\b",
    r"\bleverage\b",
    r"\bharness the power\b",
    r"\bcutting-edge\b",
    r"\brevolutionize\b",
    r"\bgame-changer\b",
    r"\bgame-changing\b",
    r"\bunlock\b",
    r"\bunleash\b",
    r"\belevate\b",
    r"\bempower\b",
    r"\bsupercharge\b",
    r"\beffortless\b",
    r"\bstate-of-the-art\b",
    r"\bblazing fast\b",
    r"\bin today's fast-paced world\b",
    r"\bdive into\b",
    r"\bdeep dive\b",
    r"\bin the world of\b",
    r"\bit's important to note\b",
    r"\bfurthermore\b",
    r"\bmoreover\b",
    r"\badditionally,\s",
    r"\brobust and scalable\b",
    r"\bbest-in-class\b",
    r"\bnext-level\b",
    r"\blook no further\b",
]

BANNED_REGEX = re.compile("|".join(BANNED_PHRASES), re.IGNORECASE)
EMOJI_REGEX = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]", flags=re.UNICODE)
DASH_REGEX = re.compile(r"[\u2013\u2014]")

ALLOWED_EXTENSIONS = {".py", ".md", ".txt", ".ts", ".tsx", ".css", ".sql", ".mjs"}
IGNORE_DIRS = {
    ".git",
    ".next",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "data",
    "env",
    "node_modules",
    "out",
    "venv",
}
IGNORE_FILES = {"next-env.d.ts", "yarn.lock"}


def check_file(file_path: Path) -> list[str]:
    errors: list[str] = []
    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return errors

    for line_num, line in enumerate(content.splitlines(), start=1):
        if match := BANNED_REGEX.search(line):
            errors.append(f"{file_path}:{line_num} contains banned phrase: '{match.group(0)}'")
        if EMOJI_REGEX.search(line):
            errors.append(f"{file_path}:{line_num} contains emoji or symbol")
        if DASH_REGEX.search(line):
            errors.append(f"{file_path}:{line_num} contains en/em dash")

    return errors


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    all_errors: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for filename in filenames:
            if filename in IGNORE_FILES:
                continue
            path = Path(dirpath) / filename
            if path.suffix in ALLOWED_EXTENSIONS:
                all_errors.extend(check_file(path))

    if all_errors:
        print("Style violations found:")
        for error in all_errors:
            print(error)
        sys.exit(1)

    print("No style violations found.")
    sys.exit(0)


if __name__ == "__main__":
    main()
