#!/usr/bin/env python3
"""Capture hidden features on deterministic target-greedy continuations.

The graph-backed native ``w1`` command first produces the exact greedy
continuation used by the promoted engine.  ``greedydump`` then independently
regenerates that continuation with genuine single-row decode calls while
capturing every residual depth.  The harness rejects the capture unless every
emitted token matches ``w1`` exactly.  This avoids both teacher-forced prefill
semantics and calling corpus continuations "speculative acceptance".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def parse_items(path: Path) -> list[list[int]]:
    rows: list[list[int]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        left, separator, right = line.partition(" | ")
        if not separator:
            raise ValueError(f"{path}:{line_number}: expected ' | ' separator")
        try:
            ids = [int(value) for value in (left + " " + right).split()]
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: non-integer token") from exc
        if not ids or any(token < 0 for token in ids):
            raise ValueError(f"{path}:{line_number}: invalid token sequence")
        rows.append(ids)
    if not rows:
        raise ValueError(f"{path}: no item rows")
    return rows


def parse_indices(raw: str | None, skip: int, count: int, available: int) -> list[int]:
    if raw:
        try:
            result = [int(value) for value in raw.split(",")]
        except ValueError as exc:
            raise ValueError("--indices must be comma-separated integers") from exc
        if not result or len(set(result)) != len(result):
            raise ValueError("--indices must be nonempty and unique")
    else:
        if skip < 0 or count < 1:
            raise ValueError("--skip must be nonnegative and --count positive")
        result = list(range(skip, skip + count))
    if min(result) < 0 or max(result) >= available:
        raise ValueError(f"item index outside [0,{available})")
    return result


def parse_w1(text: str, expected: int, generated: int) -> list[list[int]]:
    records: dict[int, list[int]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not {"rep", "prompt", "tok"}.issubset(record):
            continue
        if record["rep"] != 0:
            raise ValueError(f"unexpected w1 repetition {record['rep']}")
        prompt = int(record["prompt"])
        tokens = record["tok"]
        if prompt in records or not isinstance(tokens, list) or len(tokens) != generated:
            raise ValueError("malformed or duplicate w1 record")
        if any(not isinstance(token, int) or token < 0 for token in tokens):
            raise ValueError("invalid token in w1 record")
        records[prompt] = tokens
    if set(records) != set(range(expected)):
        raise ValueError(f"w1 returned prompt indices {sorted(records)}, expected 0..{expected - 1}")
    return [records[index] for index in range(expected)]


def checked_config(model: Path) -> dict:
    # Keep the capture script independent of torch/CUDA Python extensions.  A
    # CBIN begins with uint64 JSON length followed by the JSON header.
    with model.open("rb") as stream:
        if stream.read(8) != b"CBIN0001":
            raise ValueError(f"{model}: bad CBIN magic")
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"{model}: truncated CBIN length")
        size = int.from_bytes(raw, "little")
        if size < 2 or size > (64 << 20):
            raise ValueError(f"{model}: implausible CBIN header length {size}")
        header = json.loads(stream.read(size))
    config = header.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{model}: missing config")
    for key in ("hidden", "layers", "vocab"):
        if int(config.get(key, 0)) < 1:
            raise ValueError(f"{model}: invalid {key}")
    return config


def validate_dump(path: Path, rows: int, config: dict) -> dict:
    hidden, layers = (int(config[key]) for key in ("hidden", "layers"))
    residual_values = rows * (layers + 1) * hidden
    expected_bytes = residual_values * 2
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"{path}: {actual_bytes} bytes, expected {expected_bytes}")
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    residual = np.frombuffer(raw, dtype=np.float16, count=residual_values)
    if not np.isfinite(residual).all():
        raise ValueError(f"{path}: non-finite residual")
    result = {
        "bytes": actual_bytes,
        "expected_bytes": expected_bytes,
        "residual_min": float(residual.min()),
        "residual_max": float(residual.max()),
    }
    del residual, raw
    return result


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--indices", help="explicit comma-separated item rows; overrides skip/count")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--sequence-tokens", type=int, default=256)
    parser.add_argument("--no-determinism-check", action="store_true")
    args = parser.parse_args()

    model = (ROOT / args.model).resolve() if not args.model.is_absolute() else args.model.resolve()
    items = (ROOT / args.items).resolve() if not args.items.is_absolute() else args.items.resolve()
    out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    executable = (ROOT / "build/carthage-native").resolve()
    for path, label in ((model, "model"), (items, "items"), (executable, "native executable")):
        if not path.is_file():
            parser.error(f"{label} does not exist: {path}")
    try:
        out.relative_to(ROOT)
    except ValueError as exc:
        parser.error(f"--out must remain inside {ROOT}: {exc}")
    if args.prompt_tokens < 1 or args.sequence_tokens <= args.prompt_tokens or args.sequence_tokens % 16:
        parser.error("prompt must be positive; sequence must be larger and divisible by native chunk size 16")

    rows = parse_items(items)
    indices = parse_indices(args.indices, args.skip, args.count, len(rows))
    if any(len(rows[index]) < args.prompt_tokens for index in indices):
        parser.error("an item is shorter than --prompt-tokens")
    prompts = [rows[index][:args.prompt_tokens] for index in indices]
    generated = args.sequence_tokens - args.prompt_tokens
    config = checked_config(model)
    vocab = int(config["vocab"])
    if any(token >= vocab for prompt in prompts for token in prompt):
        parser.error("prompt contains token outside model vocabulary")

    out.mkdir(parents=True, exist_ok=True)
    prompts_path = out / "prompts.txt"
    prompts_path.write_text("".join(" ".join(map(str, prompt)) + "\n" for prompt in prompts))
    # One extra token is needed because decode row i represents token[i] and
    # its exact target is token[i+1].
    w1_command = [str(executable), "w1", str(model), str(prompts_path), str(generated + 1), "1"]
    first = run(w1_command)
    (out / "w1.stdout.txt").write_text(first.stdout)
    (out / "w1.stderr.txt").write_text(first.stderr)
    continuations = parse_w1(first.stdout, len(prompts), generated + 1)
    if not args.no_determinism_check:
        second = run(w1_command)
        (out / "w1_repeat.stdout.txt").write_text(second.stdout)
        (out / "w1_repeat.stderr.txt").write_text(second.stderr)
        repeated = parse_w1(second.stdout, len(prompts), generated + 1)
        if continuations != repeated:
            raise RuntimeError("target-greedy generation was not deterministic across fresh processes")

    commands, dumps, sequences = [], [], []
    for local_index, (source_index, prompt, continuation) in enumerate(zip(indices, prompts, continuations, strict=True)):
        if len(continuation) != generated + 1 or any(token >= vocab for token in continuation):
            raise RuntimeError("native continuation length/vocabulary validation failed")
        target = out / f"w{local_index}.bin"
        token_target = out / f"w{local_index}.tokens.txt"
        command = [str(executable), "greedydump", str(model), str(target), str(token_target),
                   ",".join(map(str, prompt)), str(generated)]
        completed = run(command)
        if completed.stdout:
            (out / f"w{local_index}.stdout.txt").write_text(completed.stdout)
        if completed.stderr:
            (out / f"w{local_index}.stderr.txt").write_text(completed.stderr)
        captured_tokens = [int(value) for value in token_target.read_text().split()]
        if captured_tokens != continuation:
            mismatch = next((i for i, (left, right) in enumerate(zip(captured_tokens, continuation, strict=False))
                             if left != right), min(len(captured_tokens), len(continuation)))
            raise RuntimeError(f"greedydump diverged from production w1 at generated token {mismatch}")
        validation = validate_dump(target, generated, config)
        commands.append(command)
        dumps.append({"path": str(target.relative_to(ROOT)), "sha256": sha256(target),
                      "tokens_path": str(token_target.relative_to(ROOT)),
                      "tokens_sha256": sha256(token_target), **validation})
        sequences.append({
            "source_item_index": source_index,
            "prompt_tokens": args.prompt_tokens,
            "generated_tokens": generated,
            "first_generated_token": continuation[0],
            "last_captured_target_token": continuation[-1],
        })
        print(json.dumps({"stage": "dump", "index": local_index, **dumps[-1]}, sort_keys=True), flush=True)

    sidecar = items.with_suffix(items.suffix + ".json")
    source_manifest = json.loads(sidecar.read_text()) if sidecar.is_file() else None
    document_ids = None
    if source_manifest and isinstance(source_manifest.get("document_ids"), list):
        document_ids = [source_manifest["document_ids"][index] for index in indices]
    manifest = {
        "schema": "carthage.target_greedy_feature_dump.v2",
        "classification": "exact S=1 target-greedy decode features; every dumped row was checked against production w1",
        "command": " ".join(shlex.quote(value) for value in __import__("sys").argv),
        "model": str(model),
        "model_sha256": sha256(model),
        "native_executable": str(executable.relative_to(ROOT)),
        "native_executable_sha256": sha256(executable),
        "items": str(items),
        "items_sha256": sha256(items),
        "items_manifest": str(sidecar) if sidecar.is_file() else None,
        "items_manifest_sha256": sha256(sidecar) if sidecar.is_file() else None,
        "indices": indices,
        "document_ids": document_ids,
        "rows": generated,
        "prompt_tokens": args.prompt_tokens,
        "generated_tokens": generated + 1,
        "determinism_checked": not args.no_determinism_check,
        "prompts_sha256": sha256(prompts_path),
        "w1_command": w1_command,
        "commands": commands,
        "sequences": sequences,
        "dumps": dumps,
        "config": {key: int(config[key]) for key in ("hidden", "layers", "vocab")},
    }
    meta = out / "meta.json"
    meta.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"stage": "complete", "manifest": str(meta), "manifest_sha256": sha256(meta),
                      "sequences": len(sequences), "rows": generated}, sort_keys=True))


if __name__ == "__main__":
    main()
