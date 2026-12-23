# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
from unittest import mock

import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.asm import gemm_a16w16_large_m as large


def bits(t):
    return t.view(torch.int16)


def test_large_m():
    """gemm_a16w16_large_m gives the bits of F.linear, or does not take the call."""
    if get_gfx() != "gfx942":
        return
    linear = F.linear

    def other_order(x, w):
        return linear(x.flip(1), w.flip(1))

    for (n, k), table in large._KERNELS.items():
        w = torch.randn(n, k, dtype=dtypes.bf16, device="cuda")
        w[1, 7], w[2, 9], w[3] = float("-inf"), float("nan"), 0.0
        rows = large.gemm_a16w16_large_m_load(w)
        assert rows == tuple(table), f"{(n, k)}: only {rows} match F.linear"
        for m in rows:
            x = torch.randn(m, k, dtype=dtypes.bf16, device="cuda")
            wide = x * torch.exp2(torch.randint_like(x, -10, 11))
            special = x.clone()
            special[0, 3], special[-1, 5] = float("nan"), float("inf")
            for name, a in (("normal", x), ("wide", wide), ("nan/inf", special)):
                assert large.gemm_a16w16_large_m_supports(a, w), (m, n, k)
                out = large.gemm_a16w16_large_m(a, w)
                same = torch.equal(bits(out), bits(F.linear(a, w)))
                assert same, f"{(m, n, k)} {name}: bits differ from F.linear"
            assert not large.gemm_a16w16_large_m_supports(x[:7], w)
            assert not large.gemm_a16w16_large_m_supports(x[:, :-16], w[:, :-16])
        with (
            mock.patch.object(large, "_loaded", {}),
            mock.patch.object(large.F, "linear", other_order),
        ):
            assert not large.gemm_a16w16_large_m_load(w)
        aiter.logger.info(f"large m N={n} K={k}: M {rows} exact")


if __name__ == "__main__":
    test_large_m()
