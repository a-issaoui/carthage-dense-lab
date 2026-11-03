#!/usr/bin/env python3
"""ROADMAP P1: start the single-slot OpenAI-compatible server (serving/app.py) on a .cbin with the native tokenizer.

    python3 tools/serve.py --model-dir models/hf/Qwen3-0.6B --cbin models/cbin/qwen3-0.6b-c4a5.cbin \\
        --api-key-file ~/.config/carthage/key            # the key file: one line, owner-only (chmod 600)
    python3 tools/serve.py ... --insecure-local          # no key: refused unless the bind address is loopback

Binds 127.0.0.1 by default. Sampling defaults come from the model's generation_config.json (temperature / top_p;
do_sample false = greedy); generation ends at its eos_token_id(s). X-Forwarded-For counts only from --trusted-proxy.
VRAM admission (X5, as carthage-server): --vram-cap-mib N > VRAM_KILL_MB > the smallest cap of this GPU's
tools/hardware_profiles > refuse to start (0 = not enforced); the device memory in use after load (device-wide:
nvidia-smi) + --vram-reserve-mib (16) must fit the cap, else exit 2. One "serve: startup {json}" stderr line.
"""
import argparse
import ipaddress
import json
import math
import os
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def read_key(path: str) -> str:
    """The key file must be a regular file owned by this user and unreadable by others; its first line is the key."""
    p = Path(path).expanduser()
    st = p.stat()
    if not stat.S_ISREG(st.st_mode):
        raise SystemExit(f"{p}: not a regular file")
    if st.st_uid != os.getuid():
        raise SystemExit(f"{p}: not owned by this user")
    if st.st_mode & 0o077:
        raise SystemExit(f"{p}: readable by others (mode {oct(st.st_mode & 0o777)}); chmod 600 it")
    key = p.read_text().splitlines()[0].strip() if p.read_text().strip() else ""
    if len(key) < 16:
        raise SystemExit(f"{p}: the key must be at least 16 characters")
    return key


def loopback_address(host: str, resolve=None):
    """The numeric address to bind when every address host resolves to is loopback, else None. The server binds the
    returned number, never the name again (a second lookup could answer differently)."""
    try:
        return host if ipaddress.ip_address(host).is_loopback else None
    except ValueError:
        pass
    import socket
    try:
        infos = (resolve or socket.getaddrinfo)(host, None)
    except OSError:
        return None
    addrs = sorted({str(i[4][0]) for i in infos})
    if not addrs or not all(ipaddress.ip_address(a.split("%")[0]).is_loopback for a in addrs):
        return None
    return next((a for a in addrs if ":" not in a), addrs[0])


def is_loopback(host: str, resolve=None) -> bool:
    return loopback_address(host, resolve) is not None


def model_settings(model_dir: Path):
    """(stop ids, defaults) from generation_config.json, else the tokenizer config's eos token."""
    gc_path = model_dir / "generation_config.json"
    gc = json.loads(gc_path.read_text()) if gc_path.exists() else {}
    eos = gc.get("eos_token_id")
    stop_ids = [eos] if isinstance(eos, int) else list(eos or [])
    defaults = {}
    if gc.get("do_sample") is False:
        defaults["temperature"] = 0.0
    else:
        for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty"):
            if isinstance(gc.get(k), (int, float)) and not isinstance(gc.get(k), bool):
                defaults[k] = float(gc[k])
    return stop_ids, defaults


def startup(decision, stage, reason, **kw):
    """The one startup summary (X5, the fields of carthage-server's that apply here)."""
    print("serve: startup " + json.dumps({"decision": decision, "stage": stage, "reason": reason, **kw}), file=sys.stderr)
    if decision == "refused":
        raise SystemExit(2)


def admission_cap(flag):
    """(cap MiB, source, gpu uuid) by carthage-server's rule; refuses (exit 2) when no cap applies."""
    import serve_plan
    if flag == 0:
        return 0.0, "--vram-cap-mib 0: admission not enforced", None
    try:
        uuid = serve_plan.smi("uuid")
        cap, src = serve_plan.resolve_cap(uuid, flag)
    except (SystemExit, OSError, subprocess.SubprocessError) as e:
        startup("refused", "cap", f"VRAM admission: {e} (pass --vram-cap-mib N, or --vram-cap-mib 0 to serve without one)")
        raise  # unreachable: startup() exits
    return cap, src, uuid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="tokenizer.json, tokenizer_config.json, generation_config.json")
    ap.add_argument("--cbin", required=True)
    ap.add_argument("--model-id", help="the id clients send (default: the model directory's name)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-len", type=int, default=4096, help="context length the engine is created with")
    ap.add_argument("--api-key-file")
    ap.add_argument("--insecure-local", action="store_true", help="no API key (loopback addresses only)")
    ap.add_argument("--max-queue", type=int, default=8)
    ap.add_argument("--rate-per-minute", type=int, default=120)
    ap.add_argument("--max-tokens-cap", type=int, default=4096)
    ap.add_argument("--trusted-proxy", action="append", default=[])
    ap.add_argument("--vram-cap-mib", type=float, help="device MiB cap (default VRAM_KILL_MB, else the hardware profile; "
                    "0 = not enforced)")
    ap.add_argument("--vram-reserve-mib", type=float, default=16.0)
    a = ap.parse_args()
    if a.vram_cap_mib is not None and not (math.isfinite(a.vram_cap_mib) and a.vram_cap_mib >= 0):
        startup("refused", "cap", "--vram-cap-mib must be a non-negative number")
    if not (math.isfinite(a.vram_reserve_mib) and a.vram_reserve_mib >= 0):
        startup("refused", "cap", "--vram-reserve-mib must be a non-negative number")
    if a.api_key_file and a.insecure_local:
        raise SystemExit("--api-key-file and --insecure-local exclude each other")
    if not a.api_key_file and not a.insecure_local:
        raise SystemExit("an API key is required: --api-key-file FILE (or --insecure-local on a loopback address)")
    for name in ("port", "max_len", "max_queue", "rate_per_minute", "max_tokens_cap"):
        if getattr(a, name) < (1 if name in ("port", "max_len", "max_tokens_cap") else 0):
            raise SystemExit(f"--{name.replace('_', '-')} must not be negative" + (" or zero" if name in ("port", "max_len", "max_tokens_cap") else ""))
    host = a.host
    if a.insecure_local:
        host = loopback_address(a.host)
        if host is None:
            raise SystemExit(f"--insecure-local refuses to bind {a.host}: not a loopback address")
    key = read_key(a.api_key_file) if a.api_key_file else None
    model_dir = Path(a.model_dir)
    stop_ids, defaults = model_settings(model_dir)
    if not stop_ids:
        raise SystemExit(f"{model_dir}: no eos_token_id in generation_config.json")

    import uvicorn
    from runtime.native_dense import NativeDense
    from runtime.native_tokenizer import NativeTokenizer
    from serving.app import ServerConfig, create_app
    tok = NativeTokenizer(str(model_dir))
    if not tok.has_chat_template:
        print(f"serve: {model_dir} has no chat template: /v1/chat/completions will refuse requests", file=sys.stderr)
    cap, cap_src, uuid = admission_cap(a.vram_cap_mib)  # before the load: refusing for want of a cap costs no load
    eng = NativeDense(a.cbin, max_len=a.max_len)
    import serve_plan
    try:
        after = float(serve_plan.smi("memory.used"))
    except (SystemExit, OSError, ValueError, subprocess.SubprocessError) as e:
        startup("refused", "post-load", f"VRAM admission: cannot read the device memory in use ({e})", gpu_uuid=uuid,
                cap_mib=cap, cap_source=cap_src)
        raise  # unreachable: startup() exits
    summary = {"gpu_uuid": uuid, "cap_mib": cap, "cap_source": cap_src, "max_len": a.max_len,
               "device_after_load_mib": after, "reserve_mib": a.vram_reserve_mib}
    if cap > 0 and after + a.vram_reserve_mib > cap:
        startup("refused", "post-load", f"VRAM admission refused: {after:.0f} MiB in use after load + "
                f"{a.vram_reserve_mib:g} MiB reserve > the {cap:g} MiB cap (lower --max-len, or raise the cap)", **summary)
    startup("serving", "post-load", None, **summary)
    cfg = ServerConfig(model_id=a.model_id or model_dir.name, api_key=key, stop_ids=stop_ids, defaults=defaults,
                       max_tokens_cap=a.max_tokens_cap, max_queue=a.max_queue, rate_per_minute=a.rate_per_minute,
                       trusted_proxies=tuple(a.trusted_proxy))
    app = create_app(cfg, eng, tok)
    from serving.http_head import MAX_HEAD, BoundedHeadH11  # the raw request head bounded as in carthage-server
    uvicorn.run(app, host=host, port=a.port, proxy_headers=False, server_header=False, log_level="info", http=BoundedHeadH11,
                h11_max_incomplete_event_size=MAX_HEAD)


if __name__ == "__main__":
    main()
