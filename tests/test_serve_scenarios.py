"""T-300: la fase previa al saque de la simulación (SC11, SC12) y el emparejado de saques."""

from __future__ import annotations

from sim_hashes import all_digests

# SC11: calculadas en `origin/main` (merge fec5df4) ANTES de tocar la simulación, con `tests/sim_hashes.py`.
_DIGESTS_MAIN = {
    "match_25": "511aae93d9647d9346c44d72fa4c35e41c4bd356b3be0a25b5665c166d407b9f",
    "degrade_25": "8ca2e2f83cc81b3fdcc9448e0cde77a4f7763140f2e433aba2d9e865045b1ef1",
    "match_30": "b76f65e5ee8c23b311f328ddc6ede67b79591555a15444b336c37881618f3b48",
    "degrade_30": "9280e2eaaa1aed58817b0d2c7452ee22ecf610bc100668eadc40c8af4c016d78",
    "rally_25": "5fb68612610ae5cfd7e0f8f6b98fae723eed8ed8fa744f2ca84535f7443f2084",
    "rally_30": "2f9fb80989c5800b4cac381c1b401574bdcb1dc6afc929ea5e83ea95fb62d274",
}


def test_sc11_sin_preserve_la_simulacion_no_cambia():
    assert all_digests() == _DIGESTS_MAIN
