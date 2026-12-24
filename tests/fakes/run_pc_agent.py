"""Envoltorio del agente del PC para `fake_ssh_pc.py` (T-272): `run_pc_agent.py <agente.py> <job.json>`.

Carga el agente SUBIDO por ruta (no el del repo) y lo ejecuta con `padel` y `pip` falsos y un opener que
sirve `$FAKE_DOWNLOAD_FILE` si está definido.
"""

import importlib.util
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pc3080_agent_uploaded", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class _Resp:
    def __init__(self, data: bytes):
        import io
        self._b = io.BytesIO(data)
        self.headers = {"Content-Type": "application/octet-stream"}

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if os.environ.get("FAKE_DISK_FULL"):  # T-289: el disco se llena a media escritura del `.part`
    import builtins
    import errno

    def _open(path, mode="r", *a, **k):
        fh = builtins.open(path, mode, *a, **k)  # noqa: SIM115 - lo cierra quien lo abre
        if str(path).endswith(".part") and "w" in mode:
            fh.write(b"x")
            fh.close()
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        return fh

    mod.open = _open

opener = None
if os.environ.get("FAKE_DOWNLOAD_FILE"):
    def opener(url):
        return _Resp(Path(os.environ["FAKE_DOWNLOAD_FILE"]).read_bytes())

sys.exit(mod.main([sys.argv[2]], padel_cmd=[sys.executable, str(here / "fake_padel.py")],
                  pip_cmd=[sys.executable, "-c", "pass"], opener=opener))
