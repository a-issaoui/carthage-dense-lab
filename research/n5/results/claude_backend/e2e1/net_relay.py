#!/usr/bin/env python3
"""A byte relay between a loopback TCP port and a Unix socket, the only route out of the E2E agent's sandbox (G372).

The agent's sandbox has its own network namespace (bwrap --unshare-net): no host service is reachable, loopback
included. Inside it, `net_relay.py PORT SOCK CMD...` listens on 127.0.0.1:PORT, forwards every connection to the Unix
socket SOCK (in the throwaway directory) and runs CMD, exiting with its status. Outside, the harness calls
serve_unix(SOCK, port) to forward SOCK to its own proxy. Standard library only: the sandbox copy runs with -I.

`net_relay.py --last CMD...` (N5 G778) runs CMD and, when it ends, kills every process of the box that is not one of
its own ancestors, then exits with CMD's status: a build daemon the agent's tools left behind (Gradle's lives three
hours) is traced by the `strace -f` above the client, which waits for it, so a finished session was held to the
time limit and recorded as a timeout (9 of 13 Java tasks, d2_java1 and d2_java2).
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path


def pump(a: socket.socket, b: socket.socket) -> None:
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    finally:
        for s, how in ((b, socket.SHUT_WR), (a, socket.SHUT_RD)):
            try:
                s.shutdown(how)
            except OSError:
                pass


def serve(listener: socket.socket, connect: Callable[[], socket.socket]) -> None:
    """Accept forever (a daemon thread): each connection is joined to connect()'s socket, both closed at the end."""
    def one(c: socket.socket) -> None:
        try:
            u = connect()
        except OSError:
            c.close()
            return
        t = threading.Thread(target=pump, args=(u, c), daemon=True)
        t.start()
        pump(c, u)
        t.join()
        c.close()
        u.close()

    def loop() -> None:
        while True:
            try:
                c, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=one, args=(c,), daemon=True).start()

    threading.Thread(target=loop, daemon=True).start()


def unix_client(path: str) -> socket.socket:
    s = socket.socket(socket.AF_UNIX)
    s.connect(path)
    return s


def serve_unix(path: str, port: int) -> socket.socket:
    """Outside the sandbox: forward the Unix socket at path to 127.0.0.1:port. Returns the listener (close to stop)."""
    ls = socket.socket(socket.AF_UNIX)
    ls.bind(path)
    ls.listen(64)
    serve(ls, lambda: socket.create_connection(("127.0.0.1", port)))
    return ls


def ancestors(pid: int) -> set[int]:
    """pid and the processes above it, read from /proc."""
    seen: set[int] = set()
    while pid > 0 and pid not in seen:
        seen.add(pid)
        try:
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return seen


def last(cmd: list[str]) -> int:
    """Run cmd; when it ends, kill what else runs here apart from this process's ancestors. cmd's status."""
    if Path("/proc/1/comm").read_text().strip() != "bwrap":  # outside a box's pid namespace this would kill the host's
        raise SystemExit("net_relay --last: refused outside a bubblewrap pid namespace")
    rc = subprocess.run(cmd).returncode
    keep = ancestors(os.getpid())
    for name in os.listdir("/proc"):
        if name.isdigit() and int(name) not in keep:
            try:
                os.kill(int(name), signal.SIGKILL)
            except OSError:  # gone already, or not ours
                pass
    return rc


def main() -> None:
    if sys.argv[1:2] == ["--last"]:
        raise SystemExit(last(sys.argv[2:]))
    port, path, cmd = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("127.0.0.1", port))
    ls.listen(64)
    serve(ls, lambda: unix_client(path))
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
