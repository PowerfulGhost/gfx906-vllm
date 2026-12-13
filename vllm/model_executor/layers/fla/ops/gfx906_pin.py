# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx906: pin the FLA chunk-prefill autotune config sets to one config.

The first GDN chunked-prefill call otherwise compiles every autotune variant
(chunk_o 36, scaled_dot_kkt 27, delta_h 12, solve_tril 16+16+12, cumsum 4+6),
which costs minutes of host CPU with the GPU idle, and re-triggers whenever the
specialization key changes (per-layer gathered/fresh tensors). Measured on
gfx906: first call >120 s with all configs vs 0.66 s pinned, steady state 4 ms.
Set VLLM_GFX906_FLA_SINGLE_CONFIG=0 to restore full autotuning.
"""

import os

from vllm.platforms import current_platform

_ENABLED = os.getenv("VLLM_GFX906_FLA_SINGLE_CONFIG", "1").lower() in {
    "1",
    "true",
    "yes",
    "on",
}

_KERNELS = (
    ("chunk_o", ("chunk_fwd_kernel_o",)),
    ("chunk_scaled_dot_kkt", ("chunk_scaled_dot_kkt_fwd_kernel",)),
    ("chunk_delta_h", ("chunk_gated_delta_rule_fwd_kernel_h_blockdim64",)),
    (
        "solve_tril",
        (
            "solve_tril_16x16_kernel",
            "merge_16x16_to_32x32_inverse_kernel",
            "merge_16x16_to_64x64_inverse_kernel",
        ),
    ),
    (
        "cumsum",
        ("chunk_local_cumsum_scalar_kernel", "chunk_local_cumsum_vector_kernel"),
    ),
)


def _pin(module, name):
    obj = getattr(module, name, None)
    # @triton.heuristics wraps @triton.autotune; the configs live on the inner object.
    for _ in range(4):
        configs = getattr(obj, "configs", None)
        if configs:
            if len(configs) > 1:
                obj.configs = configs[:1]
            return
        obj = getattr(obj, "fn", None)
        if obj is None:
            return


def apply() -> None:
    if not _ENABLED or not current_platform.is_rocm():
        return
    from vllm.platforms.rocm import on_gfx906

    if not on_gfx906():
        return
    import importlib

    pinned = 0
    for mod_name, names in _KERNELS:
        module = importlib.import_module(
            f"vllm.model_executor.layers.fla.ops.{mod_name}"
        )
        for name in names:
            _pin(module, name)
            pinned += 1
    from vllm.logger import init_logger

    init_logger(__name__).info_once(
        "gfx906: FLA chunk-prefill autotune pinned to one config per kernel "
        "(%d kernels); set VLLM_GFX906_FLA_SINGLE_CONFIG=0 to restore full tuning",
        pinned,
    )
