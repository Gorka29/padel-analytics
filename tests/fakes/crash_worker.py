"""Worker que se mata con SIGKILL en un punto dado del arranque de un trabajo (T-206, SC7).

Uso: `crash_worker.py <root> <before_proc|after_proc> <fichero_pid>`. Guarda en `<fichero_pid>` el
pid del trabajo lanzado.
"""

import os
import signal
import sys

from padel.gpuq import Queue, QueueConfig, Worker, procid
from padel.gpuq import worker as W

root, mode, pidfile = sys.argv[1:4]


def die():
    os.kill(os.getpid(), signal.SIGKILL)


orig_spawn = W.spawn_gated


def spawn(*a, **k):
    g = orig_spawn(*a, **k)
    if not os.path.exists(pidfile):
        with open(pidfile, "w") as f:
            f.write(str(g.pid))
    return g


W.spawn_gated = spawn
if mode == "before_proc":
    orig_write = W.write_json

    def write_json(path, obj):
        if path.name == "proc.json":
            die()
        orig_write(path, obj)

    W.write_json = write_json
else:
    procid.Gated.release = lambda self: die()

Worker(Queue(QueueConfig.load(root))).run_once()
