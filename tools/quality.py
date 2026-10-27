#!/usr/bin/env python3
"""Standalone held-out LM/task quality harness for native ``llscore``.

The executable, tokenizers, raw WikiText text, generated items, scores and
summaries all default below this repository. Optional task JSON is data, not an
imported Python dependency. No sibling Carthage checkout is consulted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal, overload

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "quality" / "suite"
WT2 = ROOT / "data" / "wikitext2-test.raw"
TOKENIZERS = {
    "qwen2": ROOT / "models" / "hf" / "Qwen2.5-1.5B-Instruct",
    "qwen3": ROOT / "models" / "hf" / "Qwen3-0.6B",
}
THRESHOLDS = {"d_lm_nll_max": 0.05, "d_task_acc_min_pts": -2.0}
LM_WINDOWS, LM_CONTEXT, LM_CONT = 120, 256, 16
TASK_NAMES = ("arc", "hellaswag", "lambada")


def model_family(cbin: str | Path) -> str:
    """Tokenizer family: the CBIN header's model_type (a file name need not name its model, e.g. phase-d-*.cbin);
    the file name only for a path that does not exist (summaries of runs whose artifact was removed)."""
    path = Path(cbin)
    if path.is_file():
        with path.open("rb") as f:
            if f.read(8) != b"CBIN0001":
                raise ValueError(f"{path}: not a CBIN")
            hlen = int.from_bytes(f.read(8), "little")
            if hlen > path.stat().st_size - 16:  # a corrupt length must not become a huge read
                raise ValueError(f"{path}: CBIN header length {hlen} extends beyond the file")
            family = json.loads(f.read(hlen))["config"].get("model_type")
    else:
        name = path.name.lower()
        family = "qwen3" if "qwen3" in name else "qwen2" if "qwen2" in name else None
    if family not in TOKENIZERS:
        raise ValueError(f"{path}: unsupported model family {family!r} (supported: {', '.join(sorted(TOKENIZERS))})")
    return family


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"missing {description}: {path}")
    return path


def build_items(family: str, task_data: Path | None = None) -> None:
    """Create deterministic set-A/set-B items using only local tokenizer/data files."""
    from transformers import AutoTokenizer

    tokenizer_dir = TOKENIZERS[family]
    require(tokenizer_dir / "tokenizer.json", f"{family} tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=False, local_files_only=True)
    encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]  # noqa: E731
    from tools.make_eval_items import documents
    # LM windows (items v2): document-contained, drawn from the WHOLE test text (v1 used the first 300,000 characters
    # and let windows straddle articles), with set A on even and set B on odd articles (document-disjoint), and 120
    # windows per set instead of 30 (v1 scored only 480 continuation tokens per set).
    docs = [encode(doc) for doc in documents(require(WT2, "WikiText-2 raw test text").read_text())]
    lm_windows: dict[str, list[tuple[int, int]]] = {"A": [], "B": []}
    for doc_id, doc in enumerate(docs):
        for start in range(0, len(doc) - LM_CONTEXT - LM_CONT + 1, LM_CONTEXT + LM_CONT):  # non-overlapping
            lm_windows["A" if doc_id % 2 == 0 else "B"].append((doc_id, start))

    tasks: dict[str, dict] = {}
    if task_data is not None:
        for filename, key in (("arc_easy.json", "arc"), ("hellaswag.json", "hellaswag"),
                              ("lambada.json", "lambada")):
            tasks[key] = json.loads(require(task_data / filename, key).read_text())

    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("A", "B"):
        lines: list[tuple[list[int], list[int]]] = []
        metadata: list[tuple[str, int, int, int]] = []
        if tasks:
            for i, item in enumerate(tasks["arc"][split]):
                context = encode(f"Question: {item['q']}\nAnswer:")
                for j, choice in enumerate(item["choices"]):
                    lines.append((context, encode(" " + choice)))
                    metadata.append(("arc", i, j, item["label"]))
            for i, item in enumerate(tasks["hellaswag"][split]):
                context = encode(item["ctx"])
                for j, choice in enumerate(item["choices"]):
                    lines.append((context, encode(" " + choice)))
                    metadata.append(("hellaswag", i, j, item["label"]))
            for i, item in enumerate(tasks["lambada"][split]):
                text = item["text"]
                cut = text.rstrip().rfind(" ")
                lines.append((encode(text[:cut]), encode(text[cut:])))
                metadata.append(("lambada", i, 0, 0))
        candidates = lm_windows[split]
        if len(candidates) < LM_WINDOWS:
            raise ValueError(f"split {split}: {len(candidates)} document-contained windows < {LM_WINDOWS}")
        chosen = [candidates[i * len(candidates) // LM_WINDOWS] for i in range(LM_WINDOWS)]  # evenly spaced
        for window, (doc_id, start) in enumerate(chosen):
            doc = docs[doc_id]
            lines.append((doc[start:start + LM_CONTEXT], doc[start + LM_CONTEXT:start + LM_CONTEXT + LM_CONT]))
            metadata.append(("lm", window, 0, 0))
        (OUT / f"items_{family}_{split}.manifest.json").write_text(json.dumps({
            "items_version": 2, "lm_windows": LM_WINDOWS, "lm_context": LM_CONTEXT, "lm_continuation": LM_CONT,
            "lm_documents": sorted({d for d, _ in chosen}), "lm_document_parity": "even" if split == "A" else "odd",
            "tasks": {k: len(v[split]) for k, v in tasks.items()},
            "task_data": str(task_data) if task_data else None}, indent=2) + "\n")
        item_path = OUT / f"items_{family}_{split}.txt"
        item_path.write_text("\n".join(" ".join(map(str, a)) + " | " + " ".join(map(str, b))
                                           for a, b in lines) + "\n")
        (OUT / f"items_{family}_{split}.meta.json").write_text(json.dumps(metadata) + "\n")
        print(f"{family} {split}: {len(lines)} sequences -> {item_path}")


def run(tag: str, cbin: Path, split: str) -> None:
    executable = require(ROOT / "build" / "carthage-native", "native executable")
    require(cbin, "CBIN artifact")
    family = model_family(cbin)
    items = require(OUT / f"items_{family}_{split}.txt", f"{family} set-{split} items")
    scores = OUT / f"{tag}_{split}.scores.txt"
    from tools.bench_stats import carthage_env, launch_env
    # score the measured launch configuration of a known artifact (caller-set CARTHAGE_* values win)
    environment = launch_env(cbin, os.environ, {})
    environment.update(OMP_PLACES="cores", OMP_PROC_BIND="close", CARTHAGE_MAX_LEN="512")
    command = [str(executable), "llscore", str(cbin), str(items), str(scores)]
    meta = OUT / f"items_{family}_{split}.meta.json"
    items_sha256, meta_sha256 = file_sha256(items), file_sha256(meta)  # what llscore reads, hashed before it runs
    proc = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, check=False)
    if (file_sha256(items), file_sha256(meta)) != (items_sha256, meta_sha256):
        raise RuntimeError(f"{items.name} or {meta.name} changed while llscore ran; rerun: quality.py run {tag} ...")
    record = {"tag": tag, "cbin": str(cbin.resolve()), "split": split, "returncode": proc.returncode,
              "items_sha256": items_sha256,
              "meta_sha256": meta_sha256, "command": command, "environment": carthage_env(environment), "stderr_tail": proc.stderr[-1000:]}
    (OUT / f"{tag}_{split}.run.json").write_text(json.dumps(record, indent=2) + "\n")
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command, proc.stdout, proc.stderr)
    metrics_path = OUT / f"{tag}_{split}.metrics.json"
    metrics_path.write_text(json.dumps(metrics(tag, split, cbin), indent=2, sort_keys=True) + "\n")
    print(metrics_path.read_text(), end="")


@overload
def metrics(tag: str, split: str, cbin: str | Path | None = None, *,
            per_item: Literal[False] = False) -> dict[str, float]: ...
@overload
def metrics(tag: str, split: str, cbin: str | Path | None = None, *,
            per_item: Literal[True]) -> tuple[dict[str, float], dict[tuple[str, int], int], np.ndarray]: ...
def metrics(tag: str, split: str, cbin: str | Path | None = None, *, per_item: bool = False):
    """Aggregates of a scored run; per_item also returns each task item's correctness and the LM window NLLs."""
    run_path = OUT / f"{tag}_{split}.run.json"
    record = json.loads(run_path.read_text()) if run_path.is_file() else {}
    src: str | Path = cbin if cbin is not None else json.loads(require(run_path, "run metadata").read_text())["cbin"]
    family = model_family(src)
    meta_path = require(OUT / f"items_{family}_{split}.meta.json", "item metadata")
    # scores are paired with the CURRENT item metadata: refuse items rebuilt since the run (older records lack the hash)
    if record.get("meta_sha256") not in (None, file_sha256(meta_path)):
        raise ValueError(f"{tag}_{split}: item metadata changed since the run")
    metadata = json.loads(meta_path.read_text())
    score_rows = [line.split() for line in require(OUT / f"{tag}_{split}.scores.txt", "scores").read_text().splitlines()]
    if len(score_rows) != len(metadata):
        raise ValueError(f"{tag}_{split}: {len(score_rows)} scores for {len(metadata)} items")

    choices: dict[tuple[str, int], list] = {}
    lm: list[float] = []
    lambada: list[int] = []
    item_results: dict[tuple[str, int], int] = {}
    for (task, index, _choice, label), row in zip(metadata, score_rows, strict=True):
        if len(row) not in (3, 4):  # CARTHAGE_GATE_DIGEST=1 appends a logits digest column
            raise ValueError(f"{tag}_{split}: score row with {len(row)} columns")
        logprob, ntokens, greedy = float(row[0]), int(row[1]), int(row[2])
        if task == "lm":
            lm.append(-logprob / ntokens)
        elif task == "lambada":
            lambada.append(greedy)
            item_results[(task, index)] = greedy
        else:
            choices.setdefault((task, index), [label, []])[1].append(logprob / max(ntokens, 1))
    accuracies: dict[str, list[int]] = {}
    for (task, index), (label, values) in choices.items():
        correct = int(int(np.argmax(values)) == label)
        accuracies.setdefault(task, []).append(correct)
        item_results[(task, index)] = correct

    result: dict[str, float] = {"lm_nll": float(np.mean(lm)), "lm_windows": len(lm)}
    if choices or lambada:
        result.update({"arc": float(np.mean(accuracies["arc"])),
                       "hellaswag": float(np.mean(accuracies["hellaswag"])),
                       "lambada": float(np.mean(lambada))})
        result["task_acc"] = float(np.mean([result[name] for name in TASK_NAMES]))
    if per_item:
        return result, item_results, np.asarray(lm)
    return result


def paired_delta(reference: str, candidate: str, split: str, *, samples: int = 2000, seed: int = 0) -> dict:
    ref, ref_items, ref_lm = metrics(reference, split, per_item=True)
    cand, cand_items, cand_lm = metrics(candidate, split, per_item=True)
    if len(ref_lm) != len(cand_lm):
        raise ValueError("LM window counts differ")
    records = [json.loads(require(OUT / f"{tag}_{split}.run.json", "run metadata").read_text())
               for tag in (reference, candidate)]
    for field in ("items_sha256", "meta_sha256"):
        hashes = [r.get(field) for r in records]
        # older records (all retained reports/ runs) carry neither hash; one hash alone cannot be compared
        if (hashes[0] is None) != (hashes[1] is None):
            missing = (reference, candidate)[hashes.index(None)]
            raise ValueError(f"{missing}_{split} has no {field} to compare with; regenerate it with "
                             f"quality.py run {missing} CBIN {split}")
        if hashes[0] != hashes[1]:  # the same row counts do not make the same items
            raise ValueError("reference and candidate were scored on different item files")
    rng = np.random.default_rng(seed)
    boot_nll = []
    for _ in range(samples):
        indices = rng.integers(0, len(ref_lm), len(ref_lm))
        boot_nll.append(float((cand_lm[indices] - ref_lm[indices]).mean()))
    output = {"reference": reference, "candidate": candidate, "split": split,
              "d_lm_nll": float(cand_lm.mean() - ref_lm.mean()),
              "d_lm_nll_ci": [float(np.percentile(boot_nll, 2.5)), float(np.percentile(boot_nll, 97.5))]}
    if "task_acc" in ref and "task_acc" in cand:
        keys = sorted(set(ref_items) & set(cand_items))
        grouped = {task: [(ref_items[key], cand_items[key]) for key in keys if key[0] == task]
                   for task in TASK_NAMES}
        observed = 100 * float(np.mean([np.mean([b - a for a, b in grouped[t]]) for t in TASK_NAMES]))
        boot_task = []
        for _ in range(samples):
            boot_task.append(100 * float(np.mean([
                np.mean([grouped[t][i][1] - grouped[t][i][0]
                         for i in rng.integers(0, len(grouped[t]), len(grouped[t]))]) for t in TASK_NAMES])))
        output.update({"d_task_acc_pts": observed,
                       "d_task_acc_ci": [float(np.percentile(boot_task, 2.5)),
                                          float(np.percentile(boot_task, 97.5))]})
    tolerance = 1e-12
    # The gate uses the bootstrap bound, not the point estimate: a small window set can pass on noise otherwise.
    output["passes_point_estimate"] = output["d_lm_nll"] <= THRESHOLDS["d_lm_nll_max"] + tolerance and (
        "d_task_acc_pts" not in output or output["d_task_acc_pts"] >= THRESHOLDS["d_task_acc_min_pts"])
    output["passes_available_gates"] = output["d_lm_nll_ci"][1] <= THRESHOLDS["d_lm_nll_max"] + tolerance and (
        "d_task_acc_pts" not in output or output["d_task_acc_ci"][0] >= THRESHOLDS["d_task_acc_min_pts"])
    output["gate_rule"] = "upper 95% CI of d_lm_nll and lower 95% CI of d_task_acc_pts"
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    items = sub.add_parser("items", help="build deterministic local evaluation items")
    items.add_argument("family", choices=sorted(TOKENIZERS))
    items.add_argument("--task-data", type=Path, help="directory with arc_easy/hellaswag/lambada JSON")
    execute = sub.add_parser("run", help="execute native llscore and summarize")
    execute.add_argument("tag")
    execute.add_argument("cbin", type=Path)
    execute.add_argument("split", choices=("A", "B"))
    summary = sub.add_parser("summary", help="re-summarize retained scores")
    summary.add_argument("tag")
    summary.add_argument("split", choices=("A", "B"))
    delta = sub.add_parser("delta", help="paired candidate-minus-reference quality delta")
    delta.add_argument("reference")
    delta.add_argument("candidate")
    delta.add_argument("split", choices=("A", "B"))
    delta.add_argument("--samples", type=int, default=2000)
    args = parser.parse_args()

    if args.command == "items":
        build_items(args.family, args.task_data)
    elif args.command == "run":
        run(args.tag, args.cbin, args.split)
    elif args.command == "summary":
        print(json.dumps(metrics(args.tag, args.split), indent=2, sort_keys=True))
    else:
        print(json.dumps(paired_delta(args.reference, args.candidate, args.split, samples=args.samples),
                         indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
