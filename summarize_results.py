import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=Path("results"))
    parser.add_argument("--output_csv", type=Path, default=Path("results_summary.csv"))
    return parser.parse_args()


def load_result(path):
    with path.open() as handle:
        return json.load(handle)


def average_batch_metric(batches, key):
    values = [batch[key] for batch in batches if batch.get(key) is not None]
    if not values:
        return ""
    return round(sum(values) / len(values), 6)


def summarize(path, data):
    config = data.get("config", {})
    batches = data.get("batches", [])
    epochs = data.get("epochs", [])
    decisions = data.get("decisions", [])
    overhead = data.get("overhead", {})

    last_epoch = epochs[-1] if epochs else {}
    last_decision = decisions[-1] if decisions else {}
    worker_decisions = sum(1 for decision in decisions if decision.get("target") == "workers")
    prefetch_decisions = sum(
        1 for decision in decisions if decision.get("target") == "prefetch_factor"
    )
    batch_size_decisions = sum(
        1 for decision in decisions if decision.get("target") == "batch_size"
    )

    return {
        "result_file": path.name,
        "mode": config.get("mode", ""),
        "dataset": config.get("dataset", ""),
        "model": config.get("model", ""),
        "adaptive_targets": ",".join(config.get("adaptive_targets", [])),
        "repeat_index": config.get("repeat_index", ""),
        "experiment_tag": config.get("experiment_tag", ""),
        "warmup_batches": config.get("warmup_batches", ""),
        "start_batch_size": config.get("batch_size", ""),
        "final_batch_size": last_decision.get("new_batch_size", config.get("batch_size", "")),
        "start_workers": config.get("num_workers", ""),
        "final_workers": last_decision.get("new_workers", config.get("num_workers", "")),
        "start_prefetch_factor": config.get("prefetch_factor", ""),
        "final_prefetch_factor": last_decision.get(
            "new_prefetch_factor",
            config.get("prefetch_factor", ""),
        ),
        "subset_fraction": config.get("subset_fraction", ""),
        "epochs": config.get("epochs", ""),
        "max_batches": config.get("max_batches", ""),
        "avg_data_time": last_epoch.get("avg_data_time", ""),
        "avg_batch_time": last_epoch.get("avg_batch_time", ""),
        "throughput": last_epoch.get("throughput", ""),
        "avg_cpu_utilization": average_batch_metric(batches, "cpu_utilization"),
        "avg_ram_used_mb": average_batch_metric(batches, "ram_used_mb"),
        "avg_gpu_utilization": average_batch_metric(batches, "gpu_utilization"),
        "avg_gpu_memory_used_mb": average_batch_metric(batches, "gpu_memory_used_mb"),
        "avg_gpu_memory_total_mb": average_batch_metric(batches, "gpu_memory_total_mb"),
        "avg_gpu_memory_allocated_mb": average_batch_metric(
            batches, "gpu_memory_allocated_mb"
        ),
        "avg_gpu_memory_reserved_mb": average_batch_metric(
            batches, "gpu_memory_reserved_mb"
        ),
        "avg_iteration_wall_time": last_epoch.get("avg_iteration_wall_time", ""),
        "avg_overhead_time": last_epoch.get("avg_overhead_time", ""),
        "overhead_ratio": last_epoch.get("overhead_ratio", ""),
        "measured_batches": overhead.get("measured_batches", ""),
        "total_instrumentation_time": overhead.get("total_instrumentation_time", ""),
        "avg_instrumentation_time_per_batch": overhead.get(
            "avg_instrumentation_time_per_batch", ""
        ),
        "avg_hardware_collect_time_per_batch": overhead.get(
            "avg_hardware_collect_time_per_batch", ""
        ),
        "avg_monitor_update_time_per_batch": overhead.get(
            "avg_monitor_update_time_per_batch", ""
        ),
        "avg_controller_time_per_batch": overhead.get(
            "avg_controller_time_per_batch", ""
        ),
        "avg_logger_time_per_batch": overhead.get(
            "avg_logger_time_per_batch", ""
        ),
        "total_dataloader_rebuild_time": overhead.get(
            "total_dataloader_rebuild_time", ""
        ),
        "num_decisions": len(decisions),
        "num_worker_decisions": worker_decisions,
        "num_prefetch_decisions": prefetch_decisions,
        "num_batch_size_decisions": batch_size_decisions,
    }


def main():
    args = parse_args()
    result_files = sorted(args.input_dir.glob("*.json"))

    rows = [summarize(path, load_result(path)) for path in result_files]

    fieldnames = [
        "result_file",
        "mode",
        "dataset",
        "model",
        "adaptive_targets",
        "repeat_index",
        "experiment_tag",
        "warmup_batches",
        "start_batch_size",
        "final_batch_size",
        "start_workers",
        "final_workers",
        "start_prefetch_factor",
        "final_prefetch_factor",
        "subset_fraction",
        "epochs",
        "max_batches",
        "avg_data_time",
        "avg_batch_time",
        "throughput",
        "avg_cpu_utilization",
        "avg_ram_used_mb",
        "avg_gpu_utilization",
        "avg_gpu_memory_used_mb",
        "avg_gpu_memory_total_mb",
        "avg_gpu_memory_allocated_mb",
        "avg_gpu_memory_reserved_mb",
        "avg_iteration_wall_time",
        "avg_overhead_time",
        "overhead_ratio",
        "measured_batches",
        "total_instrumentation_time",
        "avg_instrumentation_time_per_batch",
        "avg_hardware_collect_time_per_batch",
        "avg_monitor_update_time_per_batch",
        "avg_controller_time_per_batch",
        "avg_logger_time_per_batch",
        "total_dataloader_rebuild_time",
        "num_decisions",
        "num_worker_decisions",
        "num_prefetch_decisions",
        "num_batch_size_decisions",
    ]

    with args.output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Resumo guardado em: {args.output_csv}")


if __name__ == "__main__":
    main()
