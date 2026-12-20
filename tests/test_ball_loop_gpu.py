"""T-140 · 12f: el orden de los lotes al saltar los primeros es el del `DataLoader` con `shuffle=True` (necesita torch)."""

from __future__ import annotations

import pytest

from padel.detection import ball_loop

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("skip", range(0, 10))
def test_skip_first_con_el_sampler_de_torch_da_el_mismo_orden_que_shuffle(skip):
    import torch
    from torch.utils.data import BatchSampler, DataLoader, RandomSampler

    data = list(range(37))
    for epoch in (0, 1, 7):
        seed = 3 * 100003 + epoch
        old = [b.tolist() for b in DataLoader(data, batch_size=4, shuffle=True, drop_last=True, num_workers=0,
                                              generator=torch.Generator().manual_seed(seed))]
        gen = torch.Generator().manual_seed(seed)
        bs = ball_loop.SkipFirst(BatchSampler(RandomSampler(data, generator=gen), 4, drop_last=True), skip)
        new = [b.tolist() for b in DataLoader(data, batch_sampler=bs, num_workers=0, generator=gen)]
        assert new == old[skip:]
        assert len(bs) == len(old) - skip
