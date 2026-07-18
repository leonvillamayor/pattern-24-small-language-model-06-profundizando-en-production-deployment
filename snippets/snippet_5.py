import re

PY_BLOCK = re.compile(
    r"```python\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

def extract_python(text: str) -> str | None:
    """Devuelve el primer bloque de código Python o None."""
    m = PY_BLOCK.search(text)
    return m.group(1).strip() if m else None