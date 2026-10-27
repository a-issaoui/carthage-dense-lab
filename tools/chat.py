#!/usr/bin/env python3
"""Interactive terminal chat for the standalone Carthage dense engine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.native_dense import NativeDense  # noqa: E402
from runtime.production_config import apply_accepted_environment  # noqa: E402


DEFAULT_MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
DEFAULT_TOKENIZER = ROOT / "models/hf/Qwen3-0.6B"
IM_END_TOKEN = 151645


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chat with a local .cbin model through the native CUDA engine."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable the tokenizer's Qwen3 thinking mode (slower and uses more output tokens).",
    )
    parser.add_argument("--system", default=None, help="Optional system message.")
    parser.add_argument(
        "--raw-runtime",
        action="store_true",
        help="Do not apply the measured launch flags associated with the default artifact.",
    )
    return parser.parse_args()


def render_prompt(
    tokenizer, messages: list[dict[str, str]], thinking: bool = False
) -> list[int]:
    options = {
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": thinking,
    }
    try:
        return tokenizer.apply_chat_template(messages, **options)
    except TypeError:
        options.pop("enable_thinking")
        return tokenizer.apply_chat_template(messages, **options)


def stream_delta(shown: str, text: str, final: bool = False) -> tuple[str, str]:
    """(text to print now, new shown text) for the decoded text so far. A trailing U+FFFD is a UTF-8 sequence split
    across tokens that the next token completes: printing it would leave the replacement character on screen. With
    final=True (generation ended, no token will complete it) the held-back suffix is flushed as decoded."""
    stable = text if final else text.rstrip("\ufffd")
    return (stable[len(shown):] if stable.startswith(shown) else ""), stable


def main() -> int:
    args = arguments()
    if args.max_context < 2 or args.max_new < 1:
        raise SystemExit("--max-context must be at least 2 and --max-new must be positive")
    if not args.model.is_file():
        raise SystemExit(f"model not found: {args.model}")
    if not args.tokenizer.is_dir():
        raise SystemExit(f"tokenizer not found: {args.tokenizer}")

    # CBIN contains weights, not launch policy.  The accepted 359.6 tok/s result
    # used a measured set of fusions, and Engine snapshots their environment
    # flags in its constructor.  Apply them before NativeDense is created.
    runtime_config = {} if args.raw_runtime else apply_accepted_environment(args.model)

    # Load the native engine first so its OpenMP policy is applied before the
    # Transformers import can indirectly initialize an OpenMP runtime.
    engine = NativeDense(str(args.model), max_len=args.max_context)
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer,
            local_files_only=True,
            trust_remote_code=False,
        )
    except BaseException:
        engine.close()
        raise
    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    print(f"Carthage — {args.model.name}")
    if runtime_config:
        print("Runtime — accepted " + " ".join(f"{key}={value}" for key, value in sorted(runtime_config.items())))
    elif args.raw_runtime:
        print("Runtime — raw source defaults")
    print("Commands: /clear, /quit")

    try:
        while True:
            try:
                prompt = input("\nYou: ").strip()
            except EOFError:
                print()
                break

            if not prompt:
                continue
            if prompt in {"/quit", "/exit"}:
                break
            if prompt == "/clear":
                messages.clear()
                if args.system:
                    messages.append({"role": "system", "content": args.system})
                print("Conversation cleared.")
                continue

            messages.append({"role": "user", "content": prompt})
            ids = render_prompt(tokenizer, messages, args.thinking)
            if len(ids) + args.max_new > args.max_context:
                messages.pop()
                print(
                    f"Prompt is too long ({len(ids)} tokens); use /clear or "
                    "increase --max-context."
                )
                continue

            generated: list[int] = []
            displayed = [""]

            def show_token(token_id: int) -> bool:
                generated.append(token_id)  # noqa: B023
                text = tokenizer.decode(
                    generated,  # noqa: B023
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                delta, displayed[0] = stream_delta(displayed[0], text)  # noqa: B023
                print(delta, end="", flush=True)
                return True

            print("Carthage: ", end="", flush=True)
            _, stats = engine.stream(
                ids,
                args.max_new,
                stop_ids={tokenizer.eos_token_id, IM_END_TOKEN},
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                on_token=show_token,
            )
            answer = tokenizer.decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            print(stream_delta(displayed[0], answer, final=True)[0], end="", flush=True)  # display == stored answer
            messages.append({"role": "assistant", "content": answer})

            decode_tokens = max(0, int(stats["emitted"]) - 1)
            decode_seconds = float(stats["decode_ms"]) / 1000.0
            speed = decode_tokens / decode_seconds if decode_seconds > 0 else 0.0
            print(
                f"\n[prompt={len(ids)} tokens, prefill={stats['prefill_ms']:.1f} ms, "
                f"decode={speed:.1f} tok/s, finish={stats['finish']}]"
            )
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
