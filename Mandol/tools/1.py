import ast
import importlib.util
import pathlib

SRC = pathlib.Path(r"D:\learning\oop\core-hub\Mandol\src\mandol")
SKIP = {"mandol"}

names = set()
for p in SRC.rglob("*.py"):
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                names.add(node.module.split(".")[0])

names -= SKIP
missing = []
for n in sorted(names):
    try:
        spec = importlib.util.find_spec(n)
    except Exception:
        spec = None
    if spec is None:
        missing.append(n)

print("MISSING:")
for m in missing:
    print(" ", m)
print()
print("pip install " + " ".join(missing))