"""Proceso «ajeno» (T-206): atrapa TERM/INT/HUP/USR1 y deja constancia de cada señal en un fichero.

Uso: `foreign_proc.py <fichero_de_señales> <fichero_ready>`.
"""

import signal
import sys
import time
from pathlib import Path

sigfile, ready = Path(sys.argv[1]), Path(sys.argv[2])


def handler(signum, frame):
    with open(sigfile, "a") as f:
        f.write(signal.Signals(signum).name + "\n")


for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1):
    signal.signal(s, handler)
ready.write_text("ok")
while True:
    time.sleep(0.05)
