"""Repository lint rules no off-the-shelf checker enforces (run by `make test` and the pre-commit hook)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# code that runs as tools or the engine (tests assert on purpose and never run under python -O)
DIRS = ("runtime", "tools", "bench", "scripts", "w3c")
# calls with an effect: under python -O an assert drops them, so `assert f.read(8) == MAGIC` stops consuming the magic
# and every later read is shifted
EFFECTS = {"read", "readline", "readlines", "readinto", "write", "pop", "popleft", "recv", "recv_into", "send",
           "sendall", "sendto", "flush", "wait",
           "communicate", "put", "acquire", "release", "next", "__next__", "seek"}  # not get: almost always dict.get


def effectful_asserts(src: str):
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Assert):
            continue
        for call in (n for n in ast.walk(node.test) if isinstance(n, ast.Call)):
            f = call.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if name in EFFECTS:
                yield node.lineno, name


def test_no_assert_has_a_side_effect():
    bad = []
    for d in DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            for line, name in effectful_asserts(p.read_text()):
                bad.append(f"{p.relative_to(ROOT)}:{line}: assert calls {name}()")
    assert not bad, "asserts with effects (dropped by python -O); use an explicit check:\n" + "\n".join(bad)


def test_the_rule_catches_the_magic_read_and_passes_a_pure_check():
    assert list(effectful_asserts('with open(p, "rb") as f:\n    assert f.read(8) == b"CBIN0001"\n')) == [(2, "read")]
    assert list(effectful_asserts('assert p.stdout.readline().strip() == "READY"\n')) == [(1, "readline")]
    assert list(effectful_asserts('assert next(it) == 1\n')) == [(1, "next")]
    assert list(effectful_asserts('assert sock.sendall(b) is None\n')) == [(1, "sendall")]
    assert list(effectful_asserts('assert p.stdin.flush() is None\n')) == [(1, "flush")]
    assert not list(effectful_asserts('assert x.shape == (2, 3) and len(y) == 4\n'))
    assert not list(effectful_asserts('assert cfg.get("bits") == 4\n'))
