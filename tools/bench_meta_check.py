#!/usr/bin/env python3
"""N5 E40 / E44: does a bench_models report name what it measured and what else held the GPU?

  python3 tools/bench_meta_check.py REPORT.json [--pins research/n5/models.sha256]

Exit 0 when: every model in metadata.models has a sha256 equal to its pin (by file name), no model changed during the
run, metadata.device_state_before is a probe answer (not an error record) with no foreign compute process, and no row
was refused. Exit 1 listing each failure."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def failures(report: dict, pins: dict[str, str]) -> list[str]:
    meta, out = report.get("metadata", {}), []
    models = meta.get("models")
    if not models:
        out.append("metadata.models missing or empty (E40)")
    names = [Path(m.get("path", "")).name for m in models or []]
    if len(set(names)) != len(names):  # Codex q25 r2 #1: one model twice is not two models identified
        out.append(f"a model is listed more than once: {names}")
    for m in models or []:
        name = Path(m.get("path", "")).name
        if pins.get(name) != m.get("sha256"):
            out.append(f"{name}: sha256 {str(m.get('sha256'))[:12]} is not the pinned {str(pins.get(name))[:12]}")
    changed = meta.get("models_changed_during_run")
    if not isinstance(changed, list):  # Codex q25 #3: a report that never checked is not a report that found nothing
        out.append("models_changed_during_run missing: the models were not checked after the runs")
    elif changed:
        out.append(f"models changed during the run: {changed}")
    st = meta.get("device_state_before")
    if (not isinstance(st, dict) or "error" in st or not isinstance(st.get("graphics_processes"), list)
            or not isinstance(st.get("compute_pids"), list)):  # Codex q25 #2: every field a probe answer
        out.append(f"device_state_before is not a probe answer: {st!r}"[:200])
    elif st["compute_pids"]:
        out.append(f"foreign compute processes before the runs: {st['compute_pids']}")
    if "refused" in meta:
        out.append(f"a row was refused (E44): {meta['refused']}")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="check a bench_models report's identity metadata")
    ap.add_argument("report", type=Path)
    ap.add_argument("--pins", type=Path, default=ROOT / "research/n5/models.sha256")
    a = ap.parse_args(argv)
    pins = {name: h for h, name in (line.split() for line in a.pins.read_text().splitlines() if line.strip())}
    bad = failures(json.loads(a.report.read_text()), pins)
    for b in bad:
        print(b)
    if not bad:
        print(f"OK: {len(json.loads(a.report.read_text())['metadata']['models'])} model(s) pinned, device state recorded")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
