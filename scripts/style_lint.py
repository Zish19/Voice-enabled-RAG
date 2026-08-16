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
    r"\blook no further\b"
]

BANNED_REGEX = re.compile("|".join(BANNED_PHRASES), re.IGNORECASE)

# Basic emoji regex matching ranges for emojis
EMOJI_REGEX = re.compile(r"[\U00010000-\U0010ffff]", flags=re.UNICODE)

DASH_REGEX = re.compile(r"[\u2013\u2014]")

def check_file(file_path: Path) -> list[str]:
    errors = []
    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return errors # Skip non-text files

    for line_num, line in enumerate(content.splitlines(), start=1):
        if match := BANNED_REGEX.search(line):
            errors.append(f"{file_path}:{line_num} contains banned phrase: '{match.group(0)}'")
        if match := EMOJI_REGEX.search(line):
            errors.append(f"{file_path}:{line_num} contains emoji")
        if match := DASH_REGEX.search(line):
            errors.append(f"{file_path}:{line_num} contains en/em dash")
            
    return errors

def main():
    root_dir = Path(__file__).parent.parent
    allowed_extensions = {".py", ".md", ".txt"}
    ignore_dirs = {".git", "__pycache__", "venv", ".pytest_cache", ".venv"}
    
    all_errors = []
    
    for path in root_dir.rglob("*"):
        if any(part in ignore_dirs for part in path.parts):
            continue
        if path.is_file() and path.suffix in allowed_extensions:
            all_errors.extend(check_file(path))
            
    if all_errors:
        print("Style violations found:")
        for error in all_errors:
            print(error)
        sys.exit(1)
    else:
        print("No style violations found.")
        sys.exit(0)

if __name__ == "__main__":
    main()
