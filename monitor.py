from collections import deque
from math import sqrt


class Monitor:
    def __init__(self, history_size=50, moving_avg_window=10):
        self.history_size = history_size
        self.moving_avg_window = moving_avg_window
        self.history = deque(maxlen=history_size)

    def update(self, epoch, batch_idx, data_time, batch_time, throughput, hardware_metrics=None):
        entry = {
            "epoch": epoch,
            "batch": batch_idx,
            "data_time": data_time,
            "batch_time": batch_time,
            "throughput": throughput,
        }
        if hardware_metrics:
            entry.update(hardware_metrics)
        self.history.append(entry)
        return entry

    def get_history(self):
        return list(self.history)

    def _recent_window(self):
        if not self.history:
            return []
        return list(self.history)[-self.moving_avg_window :]

    def _std_dev(self, window, key):
        if not window:
            return 0.0
        values = [item[key] for item in window]
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return sqrt(variance)

    def moving_averages(self):
        window = self._recent_window()
        if not window:
            return {
                "avg_data_time": 0.0,
                "avg_batch_time": 0.0,
                "avg_throughput": 0.0,
                "data_time_std": 0.0,
                "batch_time_std": 0.0,
                "throughput_std": 0.0,
                "data_time_cv": 0.0,
                "batch_time_cv": 0.0,
                "throughput_cv": 0.0,
                "data_ratio": 0.0,
                "window_size": 0,
                "avg_cpu_utilization": None,
                "avg_ram_used_mb": None,
                "avg_gpu_utilization": None,
                "avg_gpu_memory_used_mb": None,
                "avg_gpu_memory_total_mb": None,
                "avg_gpu_memory_allocated_mb": None,
                "avg_gpu_memory_reserved_mb": None,
            }

        avg_data_time = sum(item["data_time"] for item in window) / len(window)
        avg_batch_time = sum(item["batch_time"] for item in window) / len(window)
        avg_throughput = sum(item["throughput"] for item in window) / len(window)
        data_time_std = self._std_dev(window, "data_time")
        batch_time_std = self._std_dev(window, "batch_time")
        throughput_std = self._std_dev(window, "throughput")
        data_time_cv = data_time_std / avg_data_time if avg_data_time > 0 else 0.0
        batch_time_cv = batch_time_std / avg_batch_time if avg_batch_time > 0 else 0.0
        throughput_cv = throughput_std / avg_throughput if avg_throughput > 0 else 0.0
        data_ratio = avg_data_time / avg_batch_time if avg_batch_time > 0 else 0.0

        def average_optional(key):
            values = [item[key] for item in window if item.get(key) is not None]
            if not values:
                return None
            return sum(values) / len(values)

        return {
            "avg_data_time": avg_data_time,
            "avg_batch_time": avg_batch_time,
            "avg_throughput": avg_throughput,
            "data_time_std": data_time_std,
            "batch_time_std": batch_time_std,
            "throughput_std": throughput_std,
            "data_time_cv": data_time_cv,
            "batch_time_cv": batch_time_cv,
            "throughput_cv": throughput_cv,
            "data_ratio": data_ratio,
            "window_size": len(window),
            "avg_cpu_utilization": average_optional("cpu_utilization"),
            "avg_ram_used_mb": average_optional("ram_used_mb"),
            "avg_gpu_utilization": average_optional("gpu_utilization"),
            "avg_gpu_memory_used_mb": average_optional("gpu_memory_used_mb"),
            "avg_gpu_memory_total_mb": average_optional("gpu_memory_total_mb"),
            "avg_gpu_memory_allocated_mb": average_optional("gpu_memory_allocated_mb"),
            "avg_gpu_memory_reserved_mb": average_optional("gpu_memory_reserved_mb"),
        }
