# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configure the pinned XLA before importing OpenPI or initializing JAX."""

from __future__ import annotations

import ctypes
import logging
import os
from collections.abc import Mapping

logger = logging.getLogger("i4h_tasks.openpi_pi0.runtime")

#: Blackwell compute capabilities the XLA in the pinned jaxlib 0.5.3 can target
#: (``sm_100``, ``sm_101``, ``sm_120``). It compiles an unknown one, GB300's 10.3
#: or GB10's 12.1, as the nearest known target, and its Triton GEMM kernels then
#: fail in ptxas or LLVM and abort the backend (NVBug 6935977). Every earlier
#: architecture is known.
XLA_KNOWN_BLACKWELL = frozenset({(10, 0), (10, 1), (12, 0)})
TRITON_GEMM_FLAG = "--xla_gpu_enable_triton_gemm"

#: ``CUDA_ERROR_NO_DEVICE``: the driver loaded, but CUDA_VISIBLE_DEVICES (or the host) leaves no GPU.
CUDA_ERROR_NO_DEVICE = 100


def visible_devices(num_gpus: int, environ: Mapping[str, str] = os.environ) -> str:
    """The CUDA_VISIBLE_DEVICES a ``--num-gpus`` run trains with.

    The caller's, even an empty one, else the first ``num_gpus`` GPUs.
    """
    if "CUDA_VISIBLE_DEVICES" in environ:
        return environ["CUDA_VISIBLE_DEVICES"]
    return ",".join(str(i) for i in range(num_gpus))


def cuda_device_count() -> int | None:
    """GPUs CUDA_VISIBLE_DEVICES leaves visible, asked of the driver without starting JAX.

    None when there is no driver or it gives no answer; 0 when it sees no GPU.
    """
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    error = cuda.cuInit(0)
    if error == CUDA_ERROR_NO_DEVICE:
        return 0
    count = ctypes.c_int()
    if error or cuda.cuDeviceGetCount(ctypes.byref(count)):
        return None
    return count.value


def cuda_compute_capability() -> tuple[int, int] | None:
    """Compute capability of CUDA device 0, asked of the driver without starting JAX."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0):
        return None
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / _MINOR
    if cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, device) or cuda.cuDeviceGetAttribute(
        ctypes.byref(minor), 76, device
    ):
        return None
    return major.value, minor.value


def configure_xla(capability: tuple[int, int] | None) -> None:
    """Route GEMMs through cuBLAS on a GPU the pinned XLA cannot build Triton kernels for.

    Must run before JAX creates its GPU backend, which reads ``XLA_FLAGS`` once.
    Only those GPUs pay for it: on an RTX PRO 6000 a warm PI0 inference takes
    0.05 s with Triton GEMMs and 0.36 s without. An ``XLA_FLAGS`` that already
    sets the option is left alone.
    """
    if capability is None or capability[0] < 10 or capability in XLA_KNOWN_BLACKWELL:
        return
    flags = os.environ.get("XLA_FLAGS", "")
    if TRITON_GEMM_FLAG in flags:
        return
    os.environ["XLA_FLAGS"] = f"{flags} {TRITON_GEMM_FLAG}=false".strip()
    logger.info(
        "compute capability %s.%s is newer than the pinned XLA targets; disabling its Triton GEMM fusions",
        *capability,
    )


#: ``CU_DEVICE_ATTRIBUTE_INTEGRATED``: the GPU has no memory of its own and allocates the
#: host's, as DGX Spark's GB10 and Jetson do.
CU_DEVICE_ATTRIBUTE_INTEGRATED = 18
#: JAX's allocator settings; a user who set any of them has chosen how JAX allocates.
XLA_ALLOCATOR_VARIABLES = (
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
)


def cuda_device_integrated() -> bool | None:
    """Whether CUDA device 0 shares the host's memory, asked of the driver without starting JAX."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    device, integrated = ctypes.c_int(), ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0):
        return None
    if cuda.cuDeviceGetAttribute(ctypes.byref(integrated), CU_DEVICE_ATTRIBUTE_INTEGRATED, device):
        return None
    return bool(integrated.value)


def configure_memory(integrated: bool | None) -> None:
    """Allocate on demand on a GPU that shares the host's memory (NVBug 7074718).

    JAX reserves 75% of the GPU's memory when its backend starts. On an integrated GPU
    that is 75% of the host's memory, which the simulator started next also needs.
    Must run before JAX creates its GPU backend. An allocator variable already set
    in the environment is left alone; JAX reads an empty PREALLOCATE or MEM_FRACTION
    variable as unset (an empty ALLOCATOR makes it raise).
    """
    if not integrated or any(os.environ.get(name) for name in XLA_ALLOCATOR_VARIABLES):
        return
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    logger.info("the GPU shares the host's memory; JAX allocates on demand instead of reserving 75% of it")
