"""T-279: pose de brazos del simulador (SC1, SC2)."""

from __future__ import annotations

from sim_hashes import keypoint_digests

# SC1: calculadas con `sim.py` sin tocar (commit anterior a la pose de brazos), con `tests/sim_hashes.py`.
_DIGESTS_MAIN = {
    "rally_kp_25": "be44aa13bf994f4d24b0ed98d6d85e51b79693f5e25efad6ae32ced3f1f1cf2e",
    "extra_25": "4c012c70e94fe58aed1ff00125decbcbb2548dd5c509b8e346b5082d80076f4b",
    "rally_kp_30": "cdbc2ed195d126337b1322591f0ca13a58fb231e2e7c0657b0dcf3abdf06bf13",
    "extra_30": "e726175f25097149b2f4a42c2f5c5e9bd5387c593fbf9c6f924a7ae69e3ba7a3",
}


def test_sc1_sin_pose_la_salida_no_cambia():
    assert keypoint_digests() == _DIGESTS_MAIN
