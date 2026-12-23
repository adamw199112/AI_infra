"""Run every self-contained lesson snippet in a fresh Python process."""
from pathlib import Path
import re
import subprocess
import sys

lessons = sorted(p for p in Path("docs/articles").glob("*.md") if p.stem != "index")
assert len(lessons) >= 12
for lesson in lessons:
    source = lesson.read_text(encoding="utf-8")
    programs = re.findall(r"```python\n(.*?)\n```", source, re.S)
    assert programs and "## 自测" in source and "::: details" in source, lesson
    for program in programs:
        subprocess.run([sys.executable, "-I", "-c", program], check=True, timeout=10)
    print(lesson.name, "OK", flush=True)
print(f"Validated Python examples from {len(lessons)} lessons")
