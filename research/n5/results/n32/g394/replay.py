"""N5 G394: the elastic KV's step and shrink headroom, replayed offline on E2E records (no GPU).

Each record is one server run: tasks in order, each turn a request (prompt_tokens, output_tokens). The stride follows
Engine::kv_reserve: at a request start, grow to round_up(prompt) or shrink to round_up(prompt) + headroom steps when
that is below the stride; during decode, grow when the position passes the stride. The cache's blocks at a stride
come from the slab's arithmetic (Engine::kv_slab_fit). Priced with queue n32x run 2's figures [measured]: 15.5 us a
block a decode token (3.09 ms for 200 blocks; concave beyond, so a larger gain is an upper bound) and 2 ms a resize.

Run: python3 research/n5/results/n32/g394/replay.py RECORD.json ... > replay.json"""
import json
import sys

POS = 48 * 2 * 4 * 128 * 2          # bytes of one position in every K and V buffer of the 30B
RAW = round(2440.8 * 2**20 / 1021)  # one expert block (the load line: 1,021 blocks = 2,440.8 MiB)
MAX_LEN, FITTED, EVERY = 8192, 740, 48 * 128
US_BLOCK, MS_RESIZE = 15.5, 2.0


def blocks(cap: int, step: int) -> int:
    total = POS * MAX_LEN + FITTED * RAW
    n = min(EVERY, (total - POS * step) // RAW)
    off0 = (total - n * RAW) // 256 * 256
    floor = 0 if POS * cap <= off0 else -(-(POS * cap - off0) // RAW)
    return n - min(n, floor)


def up(n: int, step: int) -> int:
    return min(MAX_LEN, -(-max(n, 1) // step) * step)


def replay(turns: list[tuple[int, int]], step: int, headroom: int) -> dict:
    cap, grows, shrinks, saved_ms, tokens, block_tokens = step, 0, 0, 0.0, 0, 0
    for prompt, out in turns:
        want = up(prompt, step)
        roomy = min(MAX_LEN, want + headroom * step)
        if want > cap:
            cap, grows = want, grows + 1
        elif roomy < cap:
            cap, shrinks = roomy, shrinks + 1
        pos = prompt
        while out > 0:  # decode: tokens at this stride, then a growth
            n = min(out, cap - pos) if cap < MAX_LEN else out
            if n > 0:
                b = blocks(cap, step)
                saved_ms += n * (b - FITTED) * US_BLOCK / 1000
                block_tokens += n * b
                tokens, pos, out = tokens + n, pos + n, out - n
            if out > 0:
                cap, grows = up(pos + 1, step), grows + 1
    cost = (grows + shrinks) * MS_RESIZE
    return {"step": step, "headroom_steps": headroom, "growths": grows, "shrinks": shrinks,
            "mean_blocks": round(block_tokens / max(tokens, 1), 1), "decode_saved_s": round(saved_ms / 1000, 2),
            "resize_s": round(cost / 1000, 3), "net_saved_s": round((saved_ms - cost) / 1000, 2)}


def main() -> None:
    out = []
    for path in sys.argv[1:]:
        rec = json.load(open(path))
        turns = [(p, o) for s in rec["summary"] for p, o in zip(s["prompt_tokens"], s["output_tokens"], strict=True)]
        wall = rec["score"]["wall_s"]
        rows = [replay(turns, step, h) for step in (256, 512, 1024, 2048) for h in (0, 1, 2)]
        for r in rows:
            r["net_saved_wall_pct"] = round(100 * r["net_saved_s"] / wall, 2)
        out.append({"record": path, "turns": len(turns), "wall_s": wall, "rows": rows})
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
