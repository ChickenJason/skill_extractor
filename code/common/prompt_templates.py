"""Load module-local UTF-8 prompts and fill <name> placeholders in one pass."""

from functools import cache
from pathlib import Path
import re

# <skill> and </skill> are literal annotation tags in the prompt examples.
_FIELD = re.compile(r"<(?!skill>)([a-z][a-z0-9_]*)>")


@cache
def _load(module_file: str, name: str) -> tuple[str, frozenset[str]]:
    path = Path(module_file).with_name("prompt_template") / f"{name}.txt"
    template = path.read_text(encoding="utf-8").rstrip("\r\n")
    if not template.strip():
        raise ValueError(f"Prompt template is empty: {path}")
    return template, frozenset(_FIELD.findall(template))


def render_template(module_file: str, name: str, **values: object) -> str:
    """Resolve relative to the caller's __file__. Never rescan inserted data."""
    template, fields = _load(module_file, name)
    if fields != values.keys():
        raise ValueError(
            f"Prompt fields differ for {module_file} ({name}.txt): "
            f"missing={sorted(fields - values.keys())}, unused={sorted(values.keys() - fields)}"
        )
    return _FIELD.sub(lambda match: str(values[match[1]]), template)
