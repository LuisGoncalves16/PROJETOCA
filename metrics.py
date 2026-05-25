import time
import json
from pathlib import Path


def _round_optional(value, digits=2):
    if value is None:
        return None
    return round(value, digits)


class MetricsLogger:
    def __init__(self, args):
        model_name = getattr(args, "model", "default")
        mode = getattr(args, "mode", "baseline")
        subset_fraction = getattr(args, "subset_fraction", 1.0)
        prefetch_factor = getattr(args, "prefetch_factor", 0)
        experiment_tag = getattr(args, "experiment_tag", "")
        repeat_index = getattr(args, "repeat_index", 0)
        adaptive_targets = getattr(args, "adaptive_targets", None)
        subset_tag = f"s{subset_fraction}".replace(".", "p")
        tag_part = f"{experiment_tag}_" if experiment_tag else ""
        repeat_part = f"r{repeat_index}_" if repeat_index else ""
        targets_part = ""
        if adaptive_targets is not None:
            safe_targets = "-".join(sorted(adaptive_targets)) or "none"
            targets_part = f"t{safe_targets}_"
        self.experiment_id = (
            f"{args.dataset}_{mode}_{model_name}_{tag_part}{repeat_part}{targets_part}w{args.num_workers}_"
            f"pf{prefetch_factor}_b{args.batch_size}_{subset_tag}_{time.time_ns()}"
        )
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)

        self.data = {
            "config": self._make_json_safe(vars(args)),
            "batches": [],
            "epochs": [],
            "decisions": [],
            "overhead": {},
        }

    def _make_json_safe(self, value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {key: self._make_json_safe(val) for key, val in value.items()}
        if isinstance(value, set):
            return sorted(self._make_json_safe(item) for item in value)
        if isinstance(value, list):
            return [self._make_json_safe(item) for item in value]
        return value

    def log_batch(
        self,
        epoch,
        batch_idx,
        data_time,
        batch_time,
        batch_size,
        hardware_metrics=None,
        global_batch_idx=None,
    ):
        throughput = batch_size / batch_time if batch_time > 0 else 0

        entry = {
            "epoch": epoch,
            "batch": batch_idx,
            "data_time": round(data_time, 6),
            "batch_time": round(batch_time, 6),
            "throughput": round(throughput, 2),
        }
        if global_batch_idx is not None:
            entry["global_batch"] = global_batch_idx
        if hardware_metrics:
            entry.update(
                {
                    "cpu_utilization": hardware_metrics.get("cpu_utilization"),
                    "ram_used_mb": hardware_metrics.get("ram_used_mb"),
                    "gpu_utilization": hardware_metrics.get("gpu_utilization"),
                    "gpu_memory_used_mb": hardware_metrics.get("gpu_memory_used_mb"),
                    "gpu_memory_total_mb": hardware_metrics.get("gpu_memory_total_mb"),
                    "gpu_memory_allocated_mb": hardware_metrics.get("gpu_memory_allocated_mb"),
                    "gpu_memory_reserved_mb": hardware_metrics.get("gpu_memory_reserved_mb"),
                }
            )
        self.data["batches"].append(entry)
        return entry

    def log_epoch(
        self,
        epoch,
        total_samples,
        total_data_time,
        total_batch_time,
        num_batches,
        total_iteration_wall_time=None,
        total_overhead_time=None,
    ):
        if num_batches == 0 or total_batch_time == 0:
            stats = {
                "epoch": epoch,
                "avg_data_time": 0.0,
                "avg_batch_time": 0.0,
                "throughput": 0.0,
                "avg_iteration_wall_time": 0.0,
                "avg_overhead_time": 0.0,
                "overhead_ratio": 0.0,
            }
            self.data["epochs"].append(stats)
            return stats

        avg_data = total_data_time / num_batches
        avg_batch = total_batch_time / num_batches
        epoch_throughput = total_samples / total_batch_time

        stats = {
            "epoch": epoch,
            "avg_data_time": round(avg_data, 6),
            "avg_batch_time": round(avg_batch, 6),
            "throughput": round(epoch_throughput, 2),
        }
        if total_iteration_wall_time is not None:
            stats["avg_iteration_wall_time"] = round(
                total_iteration_wall_time / num_batches,
                6,
            )
        if total_overhead_time is not None:
            stats["avg_overhead_time"] = round(total_overhead_time / num_batches, 6)
            if total_batch_time > 0:
                stats["overhead_ratio"] = round(total_overhead_time / total_batch_time, 6)
        self.data["epochs"].append(stats)
        return stats

    def log_decision(self, epoch, batch_idx, decision, monitor_stats):
        entry = {
            "epoch": epoch,
            "batch": batch_idx,
            "action": decision["action"],
            "target": decision["target"],
            "current_workers": decision["current_workers"],
            "new_workers": decision["new_workers"],
            "current_prefetch_factor": decision["current_prefetch_factor"],
            "new_prefetch_factor": decision["new_prefetch_factor"],
            "current_batch_size": decision["current_batch_size"],
            "new_batch_size": decision["new_batch_size"],
            "data_ratio": round(decision["data_ratio"], 6),
            "reason": decision["reason"],
            "monitor": {
                "avg_data_time": round(monitor_stats["avg_data_time"], 6),
                "avg_batch_time": round(monitor_stats["avg_batch_time"], 6),
                "avg_throughput": round(monitor_stats["avg_throughput"], 2),
                "data_time_std": round(monitor_stats["data_time_std"], 6),
                "batch_time_std": round(monitor_stats["batch_time_std"], 6),
                "throughput_std": round(monitor_stats["throughput_std"], 6),
                "data_time_cv": round(monitor_stats["data_time_cv"], 6),
                "batch_time_cv": round(monitor_stats["batch_time_cv"], 6),
                "throughput_cv": round(monitor_stats["throughput_cv"], 6),
                "data_ratio": round(monitor_stats["data_ratio"], 6),
                "window_size": monitor_stats["window_size"],
                "avg_cpu_utilization": _round_optional(
                    monitor_stats.get("avg_cpu_utilization"), 2
                ),
                "avg_ram_used_mb": _round_optional(
                    monitor_stats.get("avg_ram_used_mb"), 2
                ),
                "avg_gpu_utilization": _round_optional(
                    monitor_stats.get("avg_gpu_utilization"), 2
                ),
                "avg_gpu_memory_used_mb": _round_optional(
                    monitor_stats.get("avg_gpu_memory_used_mb"), 2
                ),
                "avg_gpu_memory_total_mb": _round_optional(
                    monitor_stats.get("avg_gpu_memory_total_mb"), 2
                ),
                "avg_gpu_memory_allocated_mb": _round_optional(
                    monitor_stats.get("avg_gpu_memory_allocated_mb"), 2
                ),
                "avg_gpu_memory_reserved_mb": _round_optional(
                    monitor_stats.get("avg_gpu_memory_reserved_mb"), 2
                ),
            },
        }
        self.data["decisions"].append(entry)
        return entry

    def log_overhead_summary(
        self,
        total_batches,
        total_instrumentation_time,
        total_hardware_collect_time,
        total_monitor_update_time,
        total_controller_time,
        total_logger_time,
        total_dataloader_rebuild_time,
    ):
        avg_divisor = total_batches if total_batches > 0 else 1
        self.data["overhead"] = {
            "measured_batches": total_batches,
            "total_instrumentation_time": round(total_instrumentation_time, 6),
            "total_hardware_collect_time": round(total_hardware_collect_time, 6),
            "total_monitor_update_time": round(total_monitor_update_time, 6),
            "total_controller_time": round(total_controller_time, 6),
            "total_logger_time": round(total_logger_time, 6),
            "total_dataloader_rebuild_time": round(total_dataloader_rebuild_time, 6),
            "avg_instrumentation_time_per_batch": round(
                total_instrumentation_time / avg_divisor,
                6,
            ),
            "avg_hardware_collect_time_per_batch": round(
                total_hardware_collect_time / avg_divisor,
                6,
            ),
            "avg_monitor_update_time_per_batch": round(
                total_monitor_update_time / avg_divisor,
                6,
            ),
            "avg_controller_time_per_batch": round(
                total_controller_time / avg_divisor,
                6,
            ),
            "avg_logger_time_per_batch": round(total_logger_time / avg_divisor, 6),
        }

    def save_json(self):
        filename = self.results_dir / f"results_{self.experiment_id}.json"
        with open(filename, "w") as f:
            json.dump(self.data, f, indent=4)
        print(f"\n[INFO] Métricas guardadas em: {filename}")
        return filename
