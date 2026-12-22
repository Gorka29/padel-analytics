"""`padel bench b03 pod-setup`: prepara el volumen de RunPod para entrenar `wasb@576x1024` de FM (T-140, RP3).

Sólo biblioteca estándar (las comprobaciones de importación abren `cv2`, `torch` y `mlflow` con `importlib`, dentro de la
función). **Comprueba antes de descargar**; si algo falla, código 2 y no se descarga nada ni se crea nada en `{data}/pt100`.

Datos: sólo el partido de entrenamiento (F). El pod baja de Zenodo `padel-data-labels.zip` (7,14 GB) al **disco del
contenedor**, comprueba su SHA-256 con `research/inventory/datasets.json` y extrae sólo `2022_BCN_FinalF_1.mp4` a
`{data}/pt100/`; baja `labels.zip` (70 MB) y extrae sólo la GT de F, que debe coincidir con el `gt_check` aprobado. Los zip se
borran siempre, también si algo falla. El partido M pasa por el disco temporal dentro del zip y no llega al volumen. Sólo
`https://zenodo.org`, sin reintentos. No lee ni escribe `data/own`.

Etiquetas subidas desde el Mac (quinta enmienda, 2026-12-22; RP3b y RP3c). Si Zenodo no responde al pod, `labels.zip`
(17020011) se baja en el Mac y `pod-send-labels` lo sube a `{POD_DATA}/pt100/z17020011/labels.zip`. `pod-setup`, tras
`preflight` y antes del vídeo: (1) si la GT de F ya está con su SHA-256, no lee ni descarga ningún zip; (2) si el zip subido
existe (fichero normal, no enlace), exige los bytes y el SHA-256 de `datasets.json` y, si no casan, código 2 sin descargar nada
(no se cae a Zenodo); (3) si no existe, descarga como siempre. El zip subido se borra al salir, con éxito o con fallo. Si
`preflight` falla no se toca. `pod-send-labels` (en el Mac) usa `padel.gpuq.remote.Remote`: comprueba el zip en local antes de
conectar, marca actividad, hace `mkdir`, `rsync` a `.part`, `sha256sum` en el pod y `mv`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import sqlite3
import sys
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

EXIT_OK, EXIT_BAD = 0, 2
ZENODO_HOST = "zenodo.org"
URLS = {
    "videos": "https://zenodo.org/records/14653706/files/padel-data-labels.zip?download=1",
    "labels": "https://zenodo.org/records/17020011/files/labels.zip?download=1",
}
CLIP = "FinalF_1"
VIDEO_NAME = f"2022_BCN_{CLIP}.mp4"
GT_NAME = f"2022_BCN_{CLIP}_ball.json"
GT_REL = ("z17020011", "labels", GT_NAME)  # {data}/pt100/z17020011/labels/…: la ruta que usan los planes
POD_DATA = "/workspace/padel/data"  # el `--data` de `benchmarks/b03/jobs/rp-setup.json` (un test lo comprueba)
LABELS_ZIP_REL = ("z17020011", "labels.zip")  # bajo `{data}/pt100`: donde `pod-send-labels` deja el zip subido
MIN_SHM_BYTES = 2 * 2**30
VOLUME_LIMIT_BYTES = 45 * 2**30  # de 50 GB
NEEDED_BYTES = 16 * 2**30  # vídeo + caché + estado, con holgura
CHUNK = 1 << 22
TIMEOUT_S = 120

Opener = Callable[[str], Any]


class SetupError(ValueError):
    """Algo no se cumple: código 2."""


# --- comprobaciones previas (antes de descargar) ----------------------------------------------------------------------
def import_failures() -> list[str]:
    """`cv2`, `torch` con CUDA y `mlflow` tienen que importar (se trabaja en la imagen del pod)."""
    out = []
    for name in ("cv2", "torch", "mlflow"):
        try:
            mod = importlib.import_module(name)
        except Exception as e:  # noqa: BLE001  (cualquier fallo de importación se informa, no se oculta)
            out.append(f"no se puede importar {name}: {type(e).__name__}: {e}")
            continue
        if name == "torch" and not mod.cuda.is_available():
            out.append("torch no ve ninguna GPU (torch.cuda.is_available() es falso)")
    return out


def sqlite_failure(root: Path) -> str | None:
    """SQLite crea, escribe y reabre una base en `root` (es MooseFS: MLflow la usa ahí)."""
    db = root / "pod-setup-check.db"
    try:
        root.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(db)
        try:
            con.execute("CREATE TABLE t (k INTEGER PRIMARY KEY, v TEXT)")
            con.execute("INSERT INTO t (v) VALUES ('ok')")
            con.commit()
        finally:
            con.close()
        con = sqlite3.connect(db)
        try:
            row = con.execute("SELECT v FROM t").fetchone()
        finally:
            con.close()
        return None if row == ("ok",) else f"SQLite reabrió {db.name} con otro contenido: {row!r}"
    except (sqlite3.Error, OSError) as e:
        return f"SQLite no funciona en {root}: {type(e).__name__}: {e}"
    finally:
        try:
            db.unlink(missing_ok=True)
        except OSError:
            pass


def used_bytes(volume: Path) -> int:
    """Lo ocupado en el volumen, **sumando ficheros** (el espacio libre de un volumen de red puede ser el del clúster)."""
    total = 0
    for p in volume.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def host_failures(platform: str | None = None, environ: Any = None) -> list[str]:
    """Fallos de entorno que `check_train_host` exigiría para `--host runpod`: Linux y `RUNPOD_POD_ID`. Así un entorno mal
    heredado falla en `pod-setup` (barato) y no tras decodificar la caché."""
    import os

    platform = sys.platform if platform is None else platform
    env = os.environ if environ is None else environ
    fails = []
    if not platform.startswith("linux"):
        fails.append("`pod-setup` exige Linux (es el pod de RunPod)")
    if not env.get("RUNPOD_POD_ID"):
        fails.append("`pod-setup` exige `RUNPOD_POD_ID` (sólo existe dentro de un pod)")
    return fails


def preflight(data: Path, *, volume: Path, shm: Path, limit_bytes: int, needed_bytes: int, min_shm_bytes: int,
              import_check: Callable[[], list[str]], host_check: Callable[[], list[str]] = host_failures) -> list[str]:
    """Lista de fallos (vacía = todo bien). No descarga ni crea nada duradero."""
    fails = list(host_check()) + list(import_check())
    try:
        shm_total = shutil.disk_usage(shm).total
    except OSError as e:
        fails.append(f"no se puede medir {shm}: {e}")
    else:
        if shm_total < min_shm_bytes:
            fails.append(f"{shm} tiene {shm_total / 2**30:.2f} GB y hacen falta {min_shm_bytes / 2**30:.0f} GB (DataLoader)")
    why = sqlite_failure(data / "b03")
    if why:
        fails.append(why)
    used = used_bytes(volume)
    if used + needed_bytes > limit_bytes:
        fails.append(f"volumen: {used / 2**30:.1f} GB ocupados + {needed_bytes / 2**30:.0f} GB necesarios pasan de "
                     f"{limit_bytes / 2**30:.0f} GB")
    return fails


# --- descarga y extracción --------------------------------------------------------------------------------------------
def _check_url(url: str) -> None:
    u = urlparse(url)
    if u.scheme != "https" or u.hostname != ZENODO_HOST:
        raise SetupError(f"sólo se descarga de https://{ZENODO_HOST} (la URL pedida es de {u.hostname!r})")


def download(url: str, target: Path, opener: Opener, *, expect_sha256: str, expect_bytes: int | None) -> None:
    """Descarga `url` a `target` (disco del contenedor) calculando el SHA-256 al vuelo. Sin reintentos; ante cualquier
    fallo borra lo escrito."""
    _check_url(url)
    h, n = hashlib.sha256(), 0
    try:
        with opener(url) as resp:
            final = resp.geturl() if hasattr(resp, "geturl") else url
            _check_url(final)  # una redirección a otro host tampoco vale
            ctype = (resp.headers.get("Content-Type") or "").lower() if getattr(resp, "headers", None) else ""
            if ctype.startswith("text/html"):
                raise SetupError("la respuesta es HTML (página intermedia), no el fichero")
            with open(target, "wb") as f:
                while chunk := resp.read(CHUNK):
                    f.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
                    if expect_bytes is not None and n > expect_bytes:  # más de lo anunciado: se corta sin bajar el resto
                        raise SetupError(f"{target.name}: se reciben más de {expect_bytes} bytes (los esperados)")
    except SetupError:
        target.unlink(missing_ok=True)
        raise
    except Exception as e:  # red, disco lleno…: sin reintento
        target.unlink(missing_ok=True)
        raise SetupError(f"descarga fallida de {Path(urlparse(url).path).name}: {type(e).__name__}: {e}") from e
    if expect_bytes is not None and n != expect_bytes:
        target.unlink(missing_ok=True)
        raise SetupError(f"{target.name}: {n} bytes y se esperaban {expect_bytes}")
    if h.hexdigest() != expect_sha256:
        target.unlink(missing_ok=True)
        raise SetupError(f"{target.name}: SHA-256 {h.hexdigest()[:12]}… distinto del de datasets.json "
                         f"({expect_sha256[:12]}…)")


def extract_member(zpath: Path, basename: str, dest: Path, *, expect_sha256: str, expect_bytes: int | None = None) -> None:
    """Extrae del zip **sólo** el miembro cuyo nombre es `basename` (uno exacto) a `dest`, comprobando su SHA-256; escribe
    en `dest.part` y renombra al final, así que no deja un fichero a medias."""
    part = dest.with_name(dest.name + ".part")
    try:
        with zipfile.ZipFile(zpath) as z:
            hits = [i for i in z.infolist() if not i.is_dir() and Path(i.filename).name == basename]
            if len(hits) != 1:
                raise SetupError(f"{basename}: {len(hits)} coincidencias en el zip (se esperaba 1)")
            dest.parent.mkdir(parents=True, exist_ok=True)
            h, n = hashlib.sha256(), 0
            with z.open(hits[0]) as src, open(part, "wb") as out:
                while chunk := src.read(CHUNK):
                    out.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
        if h.hexdigest() != expect_sha256 or (expect_bytes is not None and n != expect_bytes):
            raise SetupError(f"{basename}: SHA-256 o tamaño distintos de lo esperado")
        part.replace(dest)
    except zipfile.BadZipFile as e:
        raise SetupError(f"zip inválido: {e}") from e
    finally:
        part.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _inventory(datasets_json: Path) -> dict[str, dict[str, Any]]:
    ds = next(d for d in json.loads(datasets_json.read_text(encoding="utf-8"))["datasets"] if d["id"] == "padeltracker100")
    prev = {f["name"]: f for f in ds["previous_version"]["files"]}
    cur = {f["name"]: f for f in ds["files"]}
    return {"zip_videos": prev["padel-data-labels.zip"], "video": prev[VIDEO_NAME], "zip_labels": cur["labels.zip"]}


def _check_uploaded_zip(path: Path, entry: dict[str, Any], echo: Callable[[str], None]) -> Path:
    """`labels.zip` subido desde el Mac (RP3b): fichero normal, con los bytes y el SHA-256 de `datasets.json`. Si no, error:
    un fichero presente y malo es un fallo del operador y no se cae a Zenodo."""
    if path.is_symlink() or not path.is_file():
        raise SetupError(f"{path}: debe ser un fichero normal (no un enlace simbólico ni una carpeta)")
    if path.stat().st_size != int(entry["bytes"]):
        raise SetupError(f"labels.zip subido: {path.stat().st_size} bytes y se esperaban {entry['bytes']}")
    if _file_sha256(path) != entry["sha256"]:
        raise SetupError("labels.zip subido: SHA-256 distinto del de datasets.json")
    echo("pod-setup: labels.zip ya está en el volumen con su SHA-256; no se baja de Zenodo")
    return path


def pod_setup(
    data: str | Path, clip: str = CLIP, *, datasets_json: str | Path = "research/inventory/datasets.json",
    gt_check: str | Path = f"benchmarks/b03/gt_check_{CLIP}_17020011.json", volume: str | Path = "/workspace",
    opener: Opener | None = None, urls: dict[str, str] | None = None, tmp_root: str | Path | None = None,
    shm: str | Path = "/dev/shm", limit_bytes: int = VOLUME_LIMIT_BYTES, needed_bytes: int = NEEDED_BYTES,
    min_shm_bytes: int = MIN_SHM_BYTES, import_check: Callable[[], list[str]] = import_failures,
    host_check: Callable[[], list[str]] = host_failures, echo: Callable[[str], None] = print,
) -> int:
    """Devuelve 0 o 2. Orden: comprobaciones → descarga y extracción del vídeo de F → GT de F → borrado de los zip."""
    data = Path(data)
    urls = urls or URLS
    if ".." in data.parts:  # destino con `..`: se rechaza antes de tocar nada (ni preflight, ni abridor)
        echo(f"pod-setup: --data {str(data)!r} no es válido: lleva '..'")
        return EXIT_BAD
    if clip != CLIP:
        echo(f"pod-setup: sólo se prepara {CLIP} (partido de entrenamiento de FM), no {clip!r}")
        return EXIT_BAD
    tmp: Path | None = None
    to_delete: Path | None = None
    try:
        for u in urls.values():
            _check_url(u)
        inv = _inventory(Path(datasets_json))
        check = json.loads(Path(gt_check).read_text(encoding="utf-8"))
        fails = preflight(data, volume=Path(volume), shm=Path(shm), limit_bytes=limit_bytes, needed_bytes=needed_bytes,
                          min_shm_bytes=min_shm_bytes, import_check=import_check, host_check=host_check)
        if fails:
            for f in fails:
                echo(f"pod-setup: {f}")
            echo("pod-setup: comprobaciones fallidas; no se descarga nada")
            return EXIT_BAD
        if opener is None:
            import urllib.request

            def opener(u: str) -> Any:
                return urllib.request.urlopen(u, timeout=TIMEOUT_S)

        video_dest = data / "pt100" / VIDEO_NAME
        gt_dest = data / "pt100" / Path(*GT_REL)
        gt_ok = gt_dest.is_file() and _file_sha256(gt_dest) == check["gt_sha256"]
        uploaded: Path | None = None
        zip_up = data / "pt100" / Path(*LABELS_ZIP_REL)
        if zip_up.is_symlink() or zip_up.exists():
            to_delete = zip_up  # desde aquí empieza a usarse: se borra al salir, con éxito o con fallo
            if not gt_ok:  # con la GT de F ya puesta el zip no se lee, sólo se borra (lleva también la de M)
                uploaded = _check_uploaded_zip(zip_up, inv["zip_labels"], echo)
        tmp = Path(tempfile.mkdtemp(prefix="pod-setup-", dir=str(tmp_root) if tmp_root else None))  # disco del contenedor
        need = int(inv["zip_videos"]["bytes"]) + (1 << 30)
        if shutil.disk_usage(tmp).free < need:
            raise SetupError(f"el disco del contenedor ({tmp.parent}) no tiene sitio para el zip de "
                             f"{inv['zip_videos']['bytes'] / 2**30:.1f} GB")
        if video_dest.is_file() and _file_sha256(video_dest) == inv["video"]["sha256"]:
            echo(f"pod-setup: {VIDEO_NAME} ya está con su SHA-256; no se baja otra vez")
        else:
            zv = tmp / "padel-data-labels.zip"
            echo("pod-setup: bajando padel-data-labels.zip de Zenodo al disco del contenedor")
            download(urls["videos"], zv, opener, expect_sha256=inv["zip_videos"]["sha256"],
                     expect_bytes=int(inv["zip_videos"]["bytes"]))
            extract_member(zv, VIDEO_NAME, video_dest, expect_sha256=inv["video"]["sha256"],
                           expect_bytes=int(inv["video"]["bytes"]))
            zv.unlink(missing_ok=True)
        if check.get("video_sha256") != inv["video"]["sha256"]:
            raise SetupError("gt_check y datasets.json no coinciden en el SHA-256 del vídeo")
        if gt_ok:
            echo(f"pod-setup: {GT_NAME} ya está con su SHA-256; no se necesita labels.zip")
        else:
            if uploaded is not None:
                zl = uploaded
            else:
                zl = tmp / "labels.zip"
                echo("pod-setup: bajando labels.zip (17020011) de Zenodo")
                download(urls["labels"], zl, opener, expect_sha256=inv["zip_labels"]["sha256"],
                         expect_bytes=int(inv["zip_labels"]["bytes"]))
            extract_member(zl, GT_NAME, gt_dest, expect_sha256=check["gt_sha256"])  # = la GT que aprobó check-gt
        echo(f"pod-setup: listo; {VIDEO_NAME} y {GT_NAME} en {data / 'pt100'}")
        return EXIT_OK
    except (SetupError, OSError, KeyError, StopIteration, ValueError) as e:
        echo(f"pod-setup: {type(e).__name__}: {e}" if not isinstance(e, SetupError) else f"pod-setup: {e}")
        _clean_partial(data)
        return EXIT_BAD
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        if to_delete is not None and to_delete.is_file() and not to_delete.is_symlink():
            try:
                to_delete.unlink()
                echo("pod-setup: labels.zip subido borrado del volumen")
            except OSError as e:
                echo(f"pod-setup: AVISO no se pudo borrar {to_delete}: {e}")


def _clean_partial(data: Path) -> None:
    """Tras un fallo, quita ficheros `.part` y carpetas vacías que haya dejado esta orden en `{data}/pt100`."""
    root = data / "pt100"
    if not root.is_dir():
        return
    for p in root.rglob("*.part"):
        p.unlink(missing_ok=True)
    for d in sorted((q for q in root.rglob("*") if q.is_dir()), reverse=True):
        try:
            d.rmdir()  # sólo si está vacía
        except OSError:
            pass
    try:
        root.rmdir()
    except OSError:
        pass


EXIT_REMOTE_BAD = 1
F_MEMBER = GT_NAME  # el miembro de F que debe llevar el zip


def check_local_labels_zip(path: Path, entry: dict[str, Any]) -> str | None:
    """Comprobación local de `labels.zip` antes de conectar con el pod. Devuelve el motivo del fallo o `None`."""
    if path.is_symlink() or not path.is_file():
        return f"{path}: no es un fichero normal (falta, es una carpeta o un enlace simbólico)"
    if path.stat().st_size != int(entry["bytes"]):
        return f"{path}: {path.stat().st_size} bytes y datasets.json dice {entry['bytes']}"
    if _file_sha256(path) != entry["sha256"]:
        return f"{path}: SHA-256 distinto del de labels.zip en datasets.json"
    try:
        with zipfile.ZipFile(path) as z:
            hits = [i for i in z.infolist() if not i.is_dir() and Path(i.filename).name == F_MEMBER]
    except zipfile.BadZipFile as e:
        return f"{path}: zip inválido: {e}"
    if len(hits) != 1:
        return f"{path}: {len(hits)} miembros {F_MEMBER} (se esperaba 1)"
    return None


def _pod_labels_dest() -> tuple[str, str] | str:
    """Carpeta y fichero final de `labels.zip` en el pod, o el motivo (str) si el destino no es válido (absoluto, sin `..`)."""
    from pathlib import PurePosixPath

    base = PurePosixPath(POD_DATA)
    if not base.is_absolute() or ".." in base.parts:
        return f"destino {POD_DATA!r} no válido: debe ser absoluto y sin '..'"
    for part in LABELS_ZIP_REL:
        if part in ("", ".", "..") or "/" in part:
            return f"destino no válido: la parte {part!r} de LABELS_ZIP_REL no es un nombre simple"
    folder = f"{POD_DATA}/pt100/{LABELS_ZIP_REL[0]}"
    return folder, f"{folder}/{LABELS_ZIP_REL[1]}"


def pod_send_labels(zip_path: str | Path, *, datasets_json: str | Path = "research/inventory/datasets.json",
                    remote: Any = None, echo: Callable[[str], None] = print) -> int:
    """Sube `labels.zip` (17020011, bajado en el Mac) al volumen del pod (RP3c). Códigos: 0 bien; 2 comprobación local
    fallida (no se llama a `ssh` ni a `rsync`); 1 el SHA-256 del pod no casa; 3 conexión; 4 configuración o rsync viejo.
    Sin reintentos; cada orden remota se construye con `shlex.join`."""
    import shlex

    from padel.gpuq.remote import Remote, RemoteError
    from padel.gpuq.spec import new_id

    path = Path(zip_path)
    dest = _pod_labels_dest()
    if isinstance(dest, str):
        print(f"pod-send-labels: {dest}", file=sys.stderr)
        return EXIT_BAD
    folder, final = dest
    try:
        ds = next(d for d in json.loads(Path(datasets_json).read_text(encoding="utf-8"))["datasets"]
                  if d["id"] == "padeltracker100")
        entry = next(f for f in ds["files"] if f["name"] == "labels.zip")
    except (OSError, KeyError, StopIteration, ValueError) as e:
        print(f"pod-send-labels: no se puede leer labels.zip de {datasets_json}: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_BAD
    why = check_local_labels_zip(path, entry)
    if why:
        print(f"pod-send-labels: {why}", file=sys.stderr)
        return EXIT_BAD
    part = final + ".part"
    upload_id = new_id()
    try:
        r = remote if remote is not None else Remote.load()
        r._check_rsync()
        st = r.ssh(r.gpuq_cmd("activity", "start", upload_id))
        if st.returncode != 0:
            raise RemoteError(f"{st.stderr.decode('utf-8', 'replace').strip()} (¿imagen del pod sin `gpuq activity`?)".strip(),
                              st.returncode)
        try:
            mk = r.ssh(shlex.join(["mkdir", "-p", "--", folder]))
            if mk.returncode != 0:
                raise RemoteError(mk.stderr.decode("utf-8", "replace").strip() or "mkdir falló en el pod", 1)
            try:
                r.rsync([str(path.resolve())], r._remote_path(part))
            except RemoteError as e:
                if e.code == 1:  # fallo de rsync que no es de conexión (p. ej. volumen lleno): no deja `.part`
                    try:
                        cp = r.ssh(shlex.join(["rm", "-f", "--", part]))
                        if cp.returncode != 0:
                            print(f"pod-send-labels: AVISO no se pudo borrar {part} del pod "
                                  f"(rm salió con {cp.returncode})", file=sys.stderr)
                    except (RemoteError, OSError) as e2:  # no sustituye el error de rsync ni su código
                        print(f"pod-send-labels: AVISO no se pudo borrar {part} del pod: {e2}", file=sys.stderr)
                raise
            sh = r.ssh(shlex.join(["sha256sum", "--", part]))
            got = sh.stdout.decode("utf-8", "replace").split()[:1] if sh.returncode == 0 else []
            if got != [entry["sha256"]]:
                r.ssh(shlex.join(["rm", "-f", "--", part]))
                raise RemoteError(f"el SHA-256 de {part} en el pod ({got[0][:12] + '…' if got else 'ilegible'}) no es el de "
                                  f"datasets.json ({entry['sha256'][:12]}…); se ha borrado, sin fichero final", EXIT_REMOTE_BAD)
            mv = r.ssh(shlex.join(["mv", "-f", "--", part, final]))
            if mv.returncode != 0:
                raise RemoteError(mv.stderr.decode("utf-8", "replace").strip() or "mv falló en el pod", 1)
            echo(final)
            return EXIT_OK
        finally:
            r._activity_end(upload_id)
    except RemoteError as e:
        print(f"pod-send-labels: {e}", file=sys.stderr)
        return e.code


def cmd_pod_send_labels(a) -> int:
    return pod_send_labels(a.zip, datasets_json=a.datasets_json)


def cmd_pod_setup(a) -> int:
    return pod_setup(a.data, a.clip, datasets_json=a.datasets_json, gt_check=a.gt_check, volume=a.volume)
