import shutil
import subprocess

import torch

try:
    import psutil
except ImportError:  # pragma: no cover - optional dependency
    psutil = None


class HardwareMonitor:
    def __init__(self, enabled=False, gpu_query_interval=10):
        self.enabled = enabled
        self.gpu_query_interval = gpu_query_interval
        self._process = psutil.Process() if psutil is not None else None
        self._nvidia_smi = shutil.which("nvidia-smi")
        self._last_gpu_query_batch = None
        self._cached_gpu_metrics = {
            "gpu_utilization": None,
            "gpu_memory_used_mb": None,
            "gpu_memory_total_mb": None,
        }

        if psutil is not None:
            psutil.cpu_percent(interval=None)

    def _query_gpu_runtime_metrics(self, batch_idx):
        if self._nvidia_smi is None or not torch.cuda.is_available():
            return self._cached_gpu_metrics

        should_refresh = (
            self._last_gpu_query_batch is None
            or batch_idx is None
            or (batch_idx - self._last_gpu_query_batch) >= self.gpu_query_interval
        )

        if not should_refresh:
            return self._cached_gpu_metrics

        gpu_index = torch.cuda.current_device()
        command = [
            self._nvidia_smi,
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
            "-i",
            str(gpu_index),
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
            )
            first_line = result.stdout.strip().splitlines()[0]
            utilization, memory_used, memory_total = [
                item.strip() for item in first_line.split(",")
            ]
            self._cached_gpu_metrics = {
                "gpu_utilization": float(utilization),
                "gpu_memory_used_mb": float(memory_used),
                "gpu_memory_total_mb": float(memory_total),
            }
            self._last_gpu_query_batch = batch_idx
        except (subprocess.SubprocessError, ValueError, IndexError):
            pass

        return self._cached_gpu_metrics

    def collect(self, batch_idx=None):
        if not self.enabled:
            return {}

        metrics = {
            "cpu_utilization": None,
            "ram_used_mb": None,
            "gpu_utilization": None,
            "gpu_memory_used_mb": None,
            "gpu_memory_total_mb": None,
            "gpu_memory_allocated_mb": None,
            "gpu_memory_reserved_mb": None,
        }

        if psutil is not None:
            metrics["cpu_utilization"] = round(psutil.cpu_percent(interval=None), 2)
            metrics["ram_used_mb"] = round(self._process.memory_info().rss / (1024 ** 2), 2)

        if torch.cuda.is_available():
            runtime_gpu_metrics = self._query_gpu_runtime_metrics(batch_idx)
            metrics["gpu_utilization"] = runtime_gpu_metrics["gpu_utilization"]
            metrics["gpu_memory_used_mb"] = runtime_gpu_metrics["gpu_memory_used_mb"]
            metrics["gpu_memory_total_mb"] = runtime_gpu_metrics["gpu_memory_total_mb"]
            metrics["gpu_memory_allocated_mb"] = round(
                torch.cuda.memory_allocated() / (1024 ** 2), 2
            )
            metrics["gpu_memory_reserved_mb"] = round(
                torch.cuda.memory_reserved() / (1024 ** 2), 2
            )

        return metrics
