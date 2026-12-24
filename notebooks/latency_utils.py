"""Repeatable latency timing plus an environment report for the measurement-setup paragraph.

    from latency_utils import describe_environment, time_callable

    print(describe_environment())            # paste these facts into Section V-C
    stats = time_callable(lambda: model(x), n_warmup=50, n_runs=500)
    print(stats)                             # median, p25, p75 in ms

Rules this follows (say them in the paper):
  * batch size 1, one input sequence per call
  * warm-up calls are excluded from the timing
  * only the forward pass is timed (no data loading, no feature extraction)
  * time.perf_counter around each call, report the median of n_runs
For PyTorch, call torch.set_num_threads(k) before timing and report k.
PyTorch dynamic INT8 quantization runs on CPU only, so time the FP32 model on
CPU as well, otherwise the FP32 against INT8 comparison is not fair.
"""
import os
import platform
import subprocess
import sys
import time

import numpy as np


def _cpu_name():
    try:
        if sys.platform.startswith("win"):
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name"], text=True, timeout=15)
            return out.strip().splitlines()[0].strip()
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def describe_environment():
    info = {
        "cpu": _cpu_name(),
        "logical_cores": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        info["torch"] = "not installed"
    for mod in ("tensorflow", "tflite_runtime"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            pass
    return info


def time_callable(fn, n_warmup=50, n_runs=500):
    """Time fn() in milliseconds: warm-up calls first, then n_runs timed calls."""
    for _ in range(n_warmup):
        fn()
    t = np.empty(n_runs)
    for i in range(n_runs):
        s = time.perf_counter()
        fn()
        t[i] = (time.perf_counter() - s) * 1000.0
    return {"median_ms": float(np.median(t)),
            "p25_ms": float(np.percentile(t, 25)),
            "p75_ms": float(np.percentile(t, 75)),
            "n_warmup": n_warmup, "n_runs": n_runs}


if __name__ == "__main__":
    print(describe_environment())
    x = np.random.rand(1, 10, 22).astype("float32")
    print(time_callable(lambda: np.tanh(x @ np.random.rand(22, 64).astype("float32")),
                        n_warmup=10, n_runs=100))