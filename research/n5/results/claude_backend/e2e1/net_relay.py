#!/usr/bin/env python3
"""A byte relay between a loopback TCP port and a Unix socket, the only route out of the E2E agent's sandbox (G372).

The agent's sandbox has its own network namespace (bwrap --unshare-net): no host service is reachable, loopback
included. Inside it, `net_relay.py PORT SOCK CMD...` listens on 127.0.0.1:PORT, forwards every connection to the Unix
socket SOCK (in the throwaway directory) and runs CMD, exiting with its status. Outside, the harness calls
serve_unix(SOCK, port) to forward SOCK to its own proxy. Standard library only: the sandbox copy runs with -I.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import threading
from collections.abc import Callable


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


def main() -> None:
    port, path, cmd = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("127.0.0.1", port))
    ls.listen(64)
    serve(ls, lambda: unix_client(path))
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
