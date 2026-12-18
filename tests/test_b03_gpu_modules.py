"""T-140 · el código de GPU de B-03 es perezoso (no importa torch ni OpenCV al importarse) y sus órdenes están registradas."""

from __future__ import annotations

import subprocess
import sys

import pytest

from padel import cli
from padel.bench import b03_batch

MODULES = ("ball_models", "ball_train", "ball_predict", "ball_selftest")


@pytest.mark.parametrize("module", MODULES)
def test_importar_el_modulo_no_importa_torch_ni_opencv_ni_ultralytics(module):
    code = (
        f"import padel.detection.{module}, sys;"
        "bad = [m for m in ('torch', 'cv2', 'ultralytics', 'mlflow') if m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


@pytest.mark.parametrize("cmd", ["cache", "probe", "train", "predict", "selftest"])
def test_las_ordenes_de_gpu_estan_registradas(cmd, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["bench", "b03", cmd, "--help"])
    assert e.value.code == 0
    assert "--max-minutes" in capsys.readouterr().out


def test_el_plan_p0_checks_es_valido_y_usa_pasos_conocidos():
    plan = b03_batch.load_plan("benchmarks/b03/plans/p0-checks.json")
    steps = [s[0] for j in plan["jobs"] for s in j["steps"]]
    assert steps == ["check-gt"] * 4 + ["check-data"]


def test_los_modelos_candidatos_son_los_de_la_tabla_del_diseno():
    from padel.detection.ball_models import SPECS

    assert list(SPECS) == ["wasb@288x512", "tracknetv2@288x512", "yolo11s@1280", "tracknetv2bg@288x512", "wasb@576x1024"]
    assert SPECS["wasb@288x512"].sigma == pytest.approx(2.0)
    assert SPECS["wasb@576x1024"].sigma == pytest.approx(4.0)
    assert [SPECS[k].in_channels for k in SPECS] == [9, 9, 3, 12, 9]
