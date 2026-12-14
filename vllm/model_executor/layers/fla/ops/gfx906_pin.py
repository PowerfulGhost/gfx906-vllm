# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx906: pin the FLA chunk-prefill autotune config sets to one config.

The first GDN chunked-prefill call otherwise compiles every autotune variant
(chunk_o 36, scaled_dot_kkt 27, delta_h 12, solve_tril 16+16+12, cumsum 4+6),
which costs minutes of host CPU with the GPU idle, and re-triggers whenever the
specialization key changes (per-layer gathered/fresh tensors). Measured on
gfx906: first call >120 s with all configs vs 0.66 s pinned, steady state 4 ms.
Set VLLM_GFX906_FLA_SINGLE_CONFIG=0 to restore full autotuning.

Pinned-config override: `configs[:1]` is the *first* entry of each search list,
which for the chunk_h scan is the slowest of the set (BV=32, 2 warps: 4.08
ms/layer at the TP8 prefill shape). `VLLM_GFX906_FLA_CHUNK_H_TILE=<BV>x<warps>`
pins the chunk_h kernel to that config instead (num_stages stays 2, the
gfx906 prune value). Measured on one MI50 at T=4096, H=6 value heads, Hg=2
key heads, K=V=128, BT=64: BV=16/w=4 = 0.58-0.67 ms/layer vs 4.08 ms pinned
(6-7x, bitwise identical h/v_new/final_state), i.e. chunk_h ~149 ms -> ~22 ms
of the 2455 ms prefill. Unset/empty keeps the original first-config pin.

Second round of measured overrides (notes/33 s15, s17; GDN has 36 layers, so
per-prefill saving = per-layer delta x 36):
  * `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4` -> chunk_fwd_kernel_o
    Config({"BK":64,"BV":64}, num_warps=4, num_stages=2): -0.102 ms/layer
    (-3.66 ms/prefill), bitwise identical. Unset = pinned BK=32/BV=32/w=2.
  * `VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32` -> recompute_w_u_fwd BK/BV call
    args (they are NOT autotuned; the autotune set only varies warps/stages
    and picks 4 warps; Triton rejects config kwargs that duplicate call-site
    kwargs, so the tile is read in wy_fast.recompute_w_u_fwd). When set, this
    module also pins recompute_w_u_fwd_kernel to (warps=4, stages=2). Measured
    -0.230 ms/layer (-8.27 ms/prefill), bitwise identical; combined with
    chunk_o: -0.335 ms/layer = -12.06 ms/prefill (paired A/B, round-CV 1 %).
    Unset = BK=BV=64 + full 9-config autotune (byte-for-byte current behaviour).
"""

import os

from vllm.platforms import current_platform

_ENABLED = os.getenv("VLLM_GFX906_FLA_SINGLE_CONFIG", "1").lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# kernel name -> (default config kwargs, env var).  The env value is one `x`-separated
# integer per kwargs key (in dict order) followed by num_warps -- e.g. chunk_h
# "16x4" -> BV=16, warps=4; chunk_o "64x64x4" -> BK=64, BV=64, warps=4.  "1"/"on"
# selects the defaults; unset/empty keeps the original first-config pin.
# Only kernels whose pinned first config was measured to be suboptimal live here;
# kkt/merge64/solve_tril were swept and keep the pin (notes/33 s15).
_OVERRIDES = {
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64": (
        {"BV": 16},
        "VLLM_GFX906_FLA_CHUNK_H_TILE",
    ),
    "chunk_fwd_kernel_o": (
        {"BK": 64, "BV": 64},
        "VLLM_GFX906_FLA_CHUNK_O_TILE",
    ),
}

# recompute_w_u_fwd: BK/BV are call args (hardcoded 64/64 in wy_fast.recompute_w_u_fwd),
# not autotune config kwargs -> handled separately (env read in wy_fast; warps/stages
# pinned here when the env is set).  Not first-config-pinned when unset (autotune stays).
_RECOMPUTE_ENV = "VLLM_GFX906_FLA_RECOMPUTE_TILE"
_RECOMPUTE_MODULE = "wy_fast"
_RECOMPUTE_KERNELS = ("recompute_w_u_fwd_kernel",)
_RECOMPUTE_DEFAULT_TILE = (64, 64)
_RECOMPUTE_PIN = (4, 2)  # warps, num_stages: measured-best for BK=BV=32/64


def _parse_spec(raw, defaults, default_warps=4):
    """'<v1>x..x<warps>' / '1'/'on' -> (kwargs dict, warps); None if invalid."""
    raw = (raw or "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "on", "true", "yes"}:
        return dict(defaults), default_warps
    try:
        nums = [int(p) for p in raw.split("x")]
        if len(nums) != len(defaults) + 1 or any(n <= 0 for n in nums):
            return None
        return dict(zip(defaults, nums[:-1])), nums[-1]
    except Exception:  # noqa: BLE001
        return None


def _parse_recompute_tile(raw):
    """'<BK>x<BV>' / '1'/'on' -> (BK, BV); None if unset or invalid."""
    raw = (raw or "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "on", "true", "yes"}:
        return _RECOMPUTE_DEFAULT_TILE
    try:
        nums = [int(p) for p in raw.split("x")]
        if len(nums) not in (2, 3) or any(n <= 0 for n in nums):
            return None
        return (nums[0], nums[1])
    except Exception:  # noqa: BLE001
        return None


def _override_config(kernel_name):
    """Return the pinned triton.Config override for `kernel_name`, or None."""
    spec = _OVERRIDES.get(kernel_name)
    if not spec:
        return None
    defaults, env_name = spec
    raw = os.getenv(env_name, "")
    parsed = _parse_spec(raw, defaults)
    if parsed is None:
        if raw.strip():
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "gfx906: ignoring invalid %s=%r (expected %s; e.g. %s)",
                env_name,
                raw,
                "x".join([*defaults.keys(), "warps"]),
                "x".join([*(str(v) for v in defaults.values()), "4"]),
            )
        return None
    kwargs, warps = parsed
    from vllm.triton_utils import triton

    return triton.Config(kwargs, num_warps=warps, num_stages=2)


def _cfg_desc(cfg):
    kv = ",".join(f"{k}={v}" for k, v in cfg.kwargs.items())
    return f"{kv + ',' if kv else ''}w={cfg.num_warps},ns={cfg.num_stages}"


def _pin(module, name, override=None, pin_first=True):
    obj = getattr(module, name, None)
    # @triton.heuristics wraps @triton.autotune; the configs live on the inner object.
    for _ in range(4):
        configs = getattr(obj, "configs", None)
        if configs:
            if override is not None:
                obj.configs = [override]
            elif pin_first and len(configs) > 1:
                obj.configs = configs[:1]
            return
        obj = getattr(obj, "fn", None)
        if obj is None:
            return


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


def _pin_recompute(module, applied):
    """Pin recompute_w_u_fwd warps/stages (4, 2) when the tile env is set."""
    raw = os.getenv(_RECOMPUTE_ENV, "")
    tile = _parse_recompute_tile(raw)
    if tile is None:
        if raw.strip():
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "gfx906: ignoring invalid %s=%r (expected '<BK>x<BV>', e.g. 32x32)",
                _RECOMPUTE_ENV,
                raw,
            )
        return
    from vllm.triton_utils import triton

    warps, stages = _RECOMPUTE_PIN
    cfg = triton.Config({}, num_warps=warps, num_stages=stages)
    for name in _RECOMPUTE_KERNELS:
        _pin(module, name, override=cfg, pin_first=False)
        applied.append(
            f"{name}=BK{tile[0]}xBV{tile[1]},w={warps},ns={stages}"
        )


def apply() -> None:
    if not _ENABLED or not current_platform.is_rocm():
        return
    from vllm.platforms.rocm import on_gfx906

    if not on_gfx906():
        return
    import importlib

    pinned = 0
    applied = []
    for mod_name, names in _KERNELS:
        module = importlib.import_module(
            f"vllm.model_executor.layers.fla.ops.{mod_name}"
        )
        for name in names:
            override = _override_config(name)
            _pin(module, name, override=override, pin_first=True)
            pinned += 1
            if override is not None:
                applied.append(f"{name}={_cfg_desc(override)}")

    try:
        module = importlib.import_module(
            f"vllm.model_executor.layers.fla.ops.{_RECOMPUTE_MODULE}"
        )
        _pin_recompute(module, applied)
    except Exception:  # noqa: BLE001
        # keep the original pinned kernels working even if wy_fast cannot be imported
        from vllm.logger import init_logger

        init_logger(__name__).exception(
            "gfx906: recompute_w_u_fwd tile override could not be applied"
        )

    from vllm.logger import init_logger

    if applied:
        init_logger(__name__).info_once(
            "gfx906: FLA pin overrides active: %s",
            "  ".join(applied),
        )
    init_logger(__name__).info_once(
        "gfx906: FLA chunk-prefill autotune pinned to one config per kernel "
        "(%d kernels); set VLLM_GFX906_FLA_SINGLE_CONFIG=0 to restore full tuning",
        pinned,
    )
