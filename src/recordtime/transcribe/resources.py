"""How well training uses the machine: data-loader stalls, CPU load, GPU use and memory.

These numbers answer "is this the right instance?": a high ``data_wait`` share with
the CPUs saturated means more CPU cores (or fewer, faster GPUs); low GPU utilization
with idle CPUs means the model or batch is too small for the GPU; GPU memory says how
much larger a batch or model would fit.

GPU utilization comes from NVML (``nvidia-ml-py``, in the ``track`` extra and the CUDA
image); without it, only memory is reported.
"""

from __future__ import annotations

import importlib
import os
import time
from typing import Any

import torch


def _nvml_handle(device: torch.device) -> Any | None:  # noqa: ANN401  (pynvml has no stubs)
    if device.type != "cuda":
        return None
    try:
        nvml = importlib.import_module("pynvml")
        nvml.nvmlInit()
        return nvml, nvml.nvmlDeviceGetHandleByIndex(device.index or 0)
    except Exception:
        return None


class ResourceMeter:
    """Time spent waiting for batches versus stepping, and machine use, per interval.

    Call :meth:`waited` when a batch arrives and :meth:`stepped` after the optimizer
    step; :meth:`sample` returns the interval's averages and starts a new one.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._nvml = _nvml_handle(device)
        self._gpu_util: list[float] = []
        self.reset()

    def reset(self) -> None:
        """Start a new interval."""
        self._mark = time.perf_counter()
        self._wait = self._busy = 0.0
        self._steps = 0
        self._gpu_util = []
        self._cpu = os.times()
        self._wall = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def waited(self) -> None:
        """A batch has arrived: the time since the last step was spent waiting for it."""
        now = time.perf_counter()
        self._wait += now - self._mark
        self._mark = now

    def stepped(self) -> None:
        """The step is done (its loss was read back, so the GPU work has finished)."""
        now = time.perf_counter()
        self._busy += now - self._mark
        self._mark = now
        self._steps += 1
        if self._nvml is not None and self._steps % 10 == 0:
            nvml, handle = self._nvml
            self._gpu_util.append(float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu))

    def sample(self) -> dict[str, float]:
        """Averages over the interval since the last sample (or :meth:`reset`)."""
        total = max(self._wait + self._busy, 1e-9)
        n_cpu = os.cpu_count() or 1
        cpu = os.times()
        wall = max(time.perf_counter() - self._wall, 1e-9)
        main_cpu = (cpu.user - self._cpu.user + cpu.system - self._cpu.system) / wall
        out = {
            "sys/s_per_step": total / max(self._steps, 1),
            "sys/data_wait_share": self._wait / total,
            "sys/cpus": float(n_cpu),
            "sys/cpu_load": os.getloadavg()[0] / n_cpu if hasattr(os, "getloadavg") else -1.0,
            "sys/main_process_cpus": main_cpu,
        }
        if self.device.type == "cuda":
            free, total_mem = torch.cuda.mem_get_info(self.device)
            out["sys/gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated(self.device) / 1e9
            out["sys/gpu_mem_total_gb"] = total_mem / 1e9
            out["sys/gpu_mem_used_share"] = 1.0 - free / total_mem
        if self._gpu_util:
            out["sys/gpu_util"] = sum(self._gpu_util) / len(self._gpu_util) / 100.0
        self.reset()
        return out


def describe(metrics: dict[str, float]) -> str:
    """One short progress-line summary of :meth:`ResourceMeter.sample`."""
    parts = [
        f"data wait {metrics['sys/data_wait_share']:.0%}",
        f"CPU load {metrics['sys/cpu_load']:.0%} of {metrics['sys/cpus']:.0f}",
    ]
    if "sys/gpu_util" in metrics:
        parts.append(f"GPU {metrics['sys/gpu_util']:.0%}")
    if "sys/gpu_mem_peak_gb" in metrics:
        parts.append(
            f"GPU mem {metrics['sys/gpu_mem_peak_gb']:.1f}/{metrics['sys/gpu_mem_total_gb']:.0f} GB"
        )
    return ", ".join(parts)
