"""G790 extractor T0: the kept lists rebuilt from the recorded replies with a parser that takes the shapes the model
wrote (numbered or not, `behaviour | "words" [| call]`, `...` inside the quoted words). A line is kept when every piece
of its quoted words (8 characters or more) stands in the request, a docstring or a comment (never in code: the code
is what is wrong); the behaviour alone goes to the list.
usage: regroup.py GEN.json NOTES"""
import ast, importlib.util, io, json, re, sys, tokenize
from pathlib import Path

spec = importlib.util.spec_from_file_location("e2", "research/n5/results/claude_backend/e2e1/e2e2_tasks.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
QUOTES = "\"'`“” "


def flat(s: str) -> str:
    return " ".join(s.split())


def prose(text: str) -> str:
    """The docstrings and comments of a Python file; the whole text of any other file."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    docs = [ast.get_docstring(n, clean=False) or "" for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
    notes = [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]
    return " ".join(docs + notes)


def kept(line: str, src: str) -> str | None:
    parts = [p.strip() for p in line.split(" | ")]
    if len(parts) < 2:
        return None
    pieces = [x.strip(QUOTES) for x in flat(parts[1]).split("...")]
    pieces = [x for x in pieces if x]
    if not pieces or any(len(x) < 8 or x not in src for x in pieces):
        return None
    return re.sub(r"^\d+[.)]\s*", "", parts[0]).strip(QUOTES)


def main() -> None:
    got = json.loads(Path(sys.argv[1]).read_text()); notes = Path(sys.argv[2]); notes.mkdir(parents=True, exist_ok=True)
    for n, g in got.items():
        t = next(t for t in m.TASKS if t["name"] == n)
        src = flat(t["prompt"] + " " + " ".join(prose(c) if f.endswith(".py") else c for f, c in t["files"].items()))
        every = [x for x in g["text"].splitlines() if " | " in x]
        lines = list(dict.fromkeys(k for x in every if (k := kept(x, src))))
        if lines:
            (notes / f"{n}.txt").write_text("".join(f"{i}. {x}\n" for i, x in enumerate(lines, 1)))
        print(n, len(every), len(lines))


main()
