"""Lanzador con compuerta (T-206). Sólo `os`/`sys`: no importa `padel`.

`argv = [go_fd, status_fd, "--", *comando]`. Espera 1 byte por `go_fd`: `b"1"` → `exec` del comando
(mismo PID y grupo); EOF (el worker murió o abortó) → sale sin ejecutar nada. Si el `exec` falla,
escribe el error en `status_fd` y sale con 127.
"""

import os
import sys


def main(argv: list[str]) -> None:
    go_fd, status_fd = int(argv[0]), int(argv[1])
    command = argv[argv.index("--") + 1:]
    os.set_inheritable(status_fd, False)  # se cierra en el exec: EOF = «ya ejecutando»
    try:
        go = os.read(go_fd, 1)
    except OSError:
        go = b""
    os.close(go_fd)
    if go != b"1":
        os._exit(0)
    try:
        os.execvp(command[0], command)
    except OSError as e:
        try:
            os.write(status_fd, f"{command[0]!r}: {e}".encode(errors="replace"))
        finally:
            os._exit(127)


if __name__ == "__main__":
    main(sys.argv[1:])
