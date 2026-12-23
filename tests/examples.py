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
    order = int(re.search(r"^order: (\d+)$", source, re.M).group(1))
    if order >= 13:
        example = Path("examples/lessons") / f"{order}_{lesson.stem.replace('-', '_')}.py"
        assert example.read_text(encoding="utf-8").split("\n\n", 1)[1].strip() == programs[0].strip(), example
        assert source.count("::: details") >= 2 and "> 先读" in source, lesson
        for path in re.findall(r'AI_infra/blob/main/([^\)]+)', source):
            filename, _, anchor = path.partition("#")
            target = Path(filename)
            assert target.is_file(), (lesson, path)
            if anchor:
                headings = re.findall(r"^#{1,6} (.+)$", target.read_text(encoding="utf-8"), re.M)
                assert anchor in [h.lower().replace(" ", "-") for h in headings], (lesson, path)
    for program in programs:
        subprocess.run([sys.executable, "-I", "-c", program], check=True, timeout=10)
    print(lesson.name, "OK", flush=True)
print(f"Validated Python examples from {len(lessons)} lessons")

# Verify the loopback exercise against the three published rows.
trace = subprocess.run(
    [sys.executable, "-I", "examples/scaling/handoff.py"], check=True, timeout=40,
    capture_output=True, text=True,
).stdout.strip()
article = Path("docs/articles/prefill-decode-split.md").read_text(encoding="utf-8")
assert trace and f"```text\n{trace}\n```" in article
print("Verified KV transfer with empty, partial, and full prefix reuse")
