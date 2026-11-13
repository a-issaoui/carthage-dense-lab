"""FIXES G313: run a test body that touches CUDA in a forked child, so the pytest process never holds a CUDA context.
A context left in pytest (64 MiB) stays for the rest of the run; with a 7B engine in a later node the device went past
the host's 3,600 MiB VRAM watchdog, which killed pytest (G312). Any new in-process CUDA use (a NativeBpts / NativeDense
in the test process, a ctypes libcudart call) breaks that envelope: decorate the test with @in_child instead.
Forking is safe here because the parent has no CUDA state (tests/test_bpts_prefill_pa2.py checks it)."""
import functools
import os
import traceback


def in_child(fn):
    """The test runs in a forked child; its exception (with traceback) fails the test in the parent."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:  # the child: no pytest teardown, no atexit handlers
            os.close(r)
            code = 0
            try:
                fn(*args, **kwargs)
            except BaseException:  # every failure of the body (asserts, pytest.fail) is reported to the parent
                os.write(w, traceback.format_exc().encode())
                code = 1
            os.close(w)
            os._exit(code)
        os.close(w)
        with os.fdopen(r, "rb") as f:
            err = f.read().decode(errors="replace")
        _, status = os.waitpid(pid, 0)
        if os.waitstatus_to_exitcode(status) != 0:
            hint = ("\n(CUDA 'initialization error' in a forked child: this pytest process initialised CUDA earlier - an "
                    "in-process GPU test or torch.cuda call; run it @in_child too, FIXES G313)") if "initialization error" in err else ""
            raise AssertionError(f"{fn.__name__} failed in its child process:\n{err or f'status {status}'}{hint}")
    return run
