import argparse
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_dirs",
        nargs="+",
        default=[
            "deucalion_update/results",
            "deucalion_alexnet/results",
        ],
    )
    parser.add_argument(
        "--logs_dirs",
        nargs="+",
        default=[
            "deucalion_update/logs",
            "deucalion_alexnet/logs",
        ],
    )
    parser.add_argument("--output_dir", default="plots")
    parser.add_argument("--latest_only", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--models", nargs="*", default=None)
    return parser.parse_args()


def load_json_records(results_dirs):
    records = []
    for results_dir in results_dirs:
        for path in sorted(Path(results_dir).glob("*.json")):
            with path.open() as handle:
                data = json.load(handle)
            config = data.get("config", {})
            model_name = config.get("model") or "resnet18"
            batches = data.get("batches", [])
            epochs = data.get("epochs", [])
            decisions = data.get("decisions", [])
            last_epoch = epochs[-1] if epochs else {}
            records.append({
                "source": "json",
                "path": str(path),
                "mtime": path.stat().st_mtime,
                "dataset": config.get("dataset"),
                "mode": config.get("mode"),
                "model": model_name,
                "experiment_tag": config.get("experiment_tag", ""),
                "repeat_index": config.get("repeat_index", 0),
                "adaptive_targets": tuple(config.get("adaptive_targets", [])),
                "start_workers": config.get("num_workers"),
                "start_prefetch_factor": config.get("prefetch_factor", 2),
                "start_batch_size": config.get("batch_size", 32),
                "final_workers": decisions[-1]["new_workers"] if decisions else config.get("num_workers"),
                "final_prefetch_factor": (
                    decisions[-1].get("new_prefetch_factor", config.get("prefetch_factor", 2))
                    if decisions
                    else config.get("prefetch_factor", 2)
                ),
                "final_batch_size": (
                    decisions[-1].get("new_batch_size", config.get("batch_size", 32))
                    if decisions
                    else config.get("batch_size", 32)
                ),
                "epochs": config.get("epochs"),
                "max_batches": config.get("max_batches"),
                "subset_fraction": config.get("subset_fraction", 1.0),
                "avg_data_time": last_epoch.get("avg_data_time"),
                "avg_batch_time": last_epoch.get("avg_batch_time"),
                "throughput": last_epoch.get("throughput"),
                "avg_cpu_utilization": average_batch_metric(batches, "cpu_utilization"),
                "avg_ram_used_mb": average_batch_metric(batches, "ram_used_mb"),
                "avg_gpu_utilization": average_batch_metric(batches, "gpu_utilization"),
                "avg_gpu_memory_used_mb": average_batch_metric(batches, "gpu_memory_used_mb"),
                "avg_instrumentation_time_per_batch": data.get("overhead", {}).get(
                    "avg_instrumentation_time_per_batch"
                ),
                "overhead_ratio": last_epoch.get("overhead_ratio"),
                "num_decisions": len(decisions),
            })
    return records


def average_batch_metric(batches, key):
    values = [batch[key] for batch in batches if batch.get(key) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def parse_log_summary(path):
    text = path.read_text()
    mode_match = re.search(r"mode=(\w+)", text)
    dataset_match = re.search(r"dataset=(\w+)", text)
    model_match = re.search(r"model=(\w+)", text)
    workers_match = re.search(r"workers=(\d+)", text)
    prefetch_match = re.search(r"prefetch=(\d+)", text)
    avg_match = re.search(r"Média Data:\s*([0-9.]+)s \| Throughput:\s*([0-9.]+)", text)
    if not (mode_match and dataset_match and workers_match and avg_match):
        return None

    return {
        "dataset": dataset_match.group(1),
        "mode": mode_match.group(1),
        "model": model_match.group(1) if model_match else "resnet18",
        "start_workers": int(workers_match.group(1)),
        "final_workers": int(workers_match.group(1)),
        "start_prefetch_factor": int(prefetch_match.group(1)) if prefetch_match else 2,
        "final_prefetch_factor": int(prefetch_match.group(1)) if prefetch_match else 2,
        "avg_data_time": float(avg_match.group(1)),
        "throughput": float(avg_match.group(2)),
        "avg_cpu_utilization": None,
        "avg_ram_used_mb": None,
        "avg_gpu_utilization": None,
        "avg_gpu_memory_used_mb": None,
        "source": "log",
    }


def add_missing_log_records(records, logs_dirs):
    for logs_dir in logs_dirs:
        for path in sorted(Path(logs_dir).glob("*.out")):
            parsed = parse_log_summary(path)
            if not parsed:
                continue
            already_present = any(record["path"] == str(path) for record in records)
            if already_present:
                continue
            records.append(
                {
                    **parsed,
                    "path": str(path),
                    "mtime": path.stat().st_mtime,
                    "experiment_tag": "",
                    "repeat_index": 0,
                    "adaptive_targets": tuple(),
                    "start_batch_size": 32,
                    "final_batch_size": 32,
                    "epochs": 1 if parsed["mode"] == "baseline" else 2,
                    "max_batches": 20 if "base_imagenet" in path.name else 40 if "adapt_imagenet" in path.name else 60,
                    "subset_fraction": 0.5 if "imagenet" in path.name else 1.0,
                    "avg_batch_time": None,
                    "avg_instrumentation_time_per_batch": None,
                    "overhead_ratio": None,
                    "num_decisions": None,
                }
            )
    return records


def select_latest_records(records):
    latest = {}
    for record in records:
        key = (
            record["dataset"],
            record["mode"],
            record["model"],
            record["start_workers"],
            record.get("start_batch_size", 32),
            record.get("start_prefetch_factor", 2),
            record.get("subset_fraction", 1.0),
            record.get("epochs"),
            record.get("max_batches"),
            record.get("experiment_tag", ""),
            record.get("repeat_index", 0),
            record.get("adaptive_targets", tuple()),
        )
        current = latest.get(key)
        if current is None or record.get("mtime", 0) > current.get("mtime", 0):
            latest[key] = record
    return list(latest.values())


def filter_records(records, dataset, model=None):
    items = [record for record in records if record["dataset"] == dataset]
    if model is not None:
        items = [record for record in items if record["model"] == model]
    return sorted(
        items,
        key=lambda item: (
            item.get("experiment_tag", item["mode"]),
            item["start_workers"],
            item.get("start_prefetch_factor", 2),
            item.get("repeat_index", 0),
        ),
    )


def mean_std(values):
    if not values:
        return None, None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(variance)


def classify_record(record):
    experiment_tag = record.get("experiment_tag")
    if experiment_tag:
        return experiment_tag
    if record["mode"] == "baseline":
        return "baseline"
    targets = set(record.get("adaptive_targets", ()))
    if targets == {"workers"}:
        return "workers_only"
    if targets == {"prefetch_factor"}:
        return "prefetch_only"
    if targets == {"batch_size"}:
        return "batch_only"
    return record["mode"]


def display_label(group_name):
    mapping = {
        "baseline": "baseline",
        "baseline_gpu": "baseline_gpu",
        "workers_only": "workers_only",
        "prefetch_only": "prefetch_only",
        "batch_only": "batch_only",
        "full_adaptive": "full_adaptive",
        "adaptive": "adaptive",
    }
    return mapping.get(group_name, group_name)


def display_metric(metric):
    mapping = {
        "throughput": "throughput (samples/s)",
        "avg_data_time": "avg data time (s)",
        "avg_cpu_utilization": "avg cpu utilization (%)",
        "avg_gpu_utilization": "avg gpu utilization (%)",
        "avg_instrumentation_time_per_batch": "overhead per batch (s)",
        "overhead_ratio": "overhead ratio",
    }
    return mapping.get(metric, metric.replace("_", " "))


def color_for_group(group_name):
    mapping = {
        "baseline": "#4c78a8",
        "baseline_gpu": "#4c78a8",
        "workers_only": "#f58518",
        "prefetch_only": "#54a24b",
        "batch_only": "#e45756",
        "full_adaptive": "#b279a2",
        "adaptive": "#b279a2",
    }
    return mapping.get(group_name, "#777777")


def aggregate_records(items, metric):
    groups = {}
    for item in items:
        value = item.get(metric)
        if value is None:
            continue
        group_name = classify_record(item)
        groups.setdefault(group_name, []).append(float(value))

    preferred_order = [
        "baseline",
        "baseline_gpu",
        "workers_only",
        "prefetch_only",
        "batch_only",
        "full_adaptive",
        "adaptive",
    ]

    ordered_names = [name for name in preferred_order if name in groups]
    ordered_names.extend(sorted(name for name in groups if name not in ordered_names))

    aggregated = []
    for name in ordered_names:
        mean, std = mean_std(groups[name])
        aggregated.append(
            {
                "name": name,
                "label": display_label(name),
                "mean": mean,
                "std": std,
                "count": len(groups[name]),
                "color": color_for_group(name),
            }
        )
    return aggregated


def plot_metric(records, dataset, metric, output_dir, model=None):
    items = filter_records(records, dataset, model=model)
    if not items:
        return None

    aggregated = aggregate_records(items, metric)
    if not aggregated:
        return None

    labels = [group["label"] for group in aggregated]
    values = [group["mean"] for group in aggregated]
    errors = [group["std"] for group in aggregated]
    colors = [group["color"] for group in aggregated]

    plt.figure(figsize=(10.5, 5.4))
    bars = plt.bar(
        labels,
        values,
        color=colors,
        yerr=errors,
        capsize=6,
        ecolor="#333333",
    )
    plt.ylabel(display_metric(metric))
    title = f"{dataset}"
    if model:
        title += f" ({model})"
    plt.title(title)
    plt.grid(axis="y", alpha=0.25)
    legend_items = []
    seen = set()
    for group in aggregated:
        key = (group["label"], group["color"])
        if key in seen:
            continue
        seen.add(key)
        legend_items.append(Patch(color=group["color"], label=group["label"]))
    if legend_items:
        plt.legend(
            handles=legend_items,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=False,
        )
    ymax = max(value + error for value, error in zip(values, errors))
    offset = ymax * 0.02 if ymax else 0.02
    for bar, value, error, group in zip(bars, values, errors, aggregated):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + error + offset,
            f"{value:.2f}\n±{error:.2f}\n(n={group['count']})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.xticks(rotation=0)
    plt.subplots_adjust(bottom=0.16, right=0.8)
    plt.tight_layout()

    suffix = f"_{model}" if model else ""
    output_path = Path(output_dir) / f"{dataset}{suffix}_{metric}.png"
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_worker_decisions(data, output_dir):
    config = data["config"]
    decisions = data.get("decisions", [])
    if not decisions:
        return None

    x = [f"E{entry['epoch']}B{entry['batch']}" for entry in decisions]
    y = [entry["new_workers"] for entry in decisions]

    plt.figure(figsize=(9, 4.8))
    plt.plot(x, y, marker="o", color="#d62728")
    plt.ylabel("workers")
    plt.xlabel("decision point")
    plt.title(f"Adaptive workers - {config.get('dataset')} ({config.get('model') or 'resnet18'})")
    plt.grid(alpha=0.25)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_path = Path(output_dir) / (
        f"workers_{config.get('dataset')}_{config.get('model') or 'resnet18'}_"
        f"w{config.get('num_workers')}_pf{config.get('prefetch_factor', 2)}.png"
    )
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_prefetch_decisions(data, output_dir):
    config = data["config"]
    decisions = data.get("decisions", [])
    if not decisions:
        return None

    x = [f"E{entry['epoch']}B{entry['batch']}" for entry in decisions]
    y = [entry.get("new_prefetch_factor", config.get("prefetch_factor", 2)) for entry in decisions]

    plt.figure(figsize=(9, 4.8))
    plt.plot(x, y, marker="o", color="#2ca02c")
    plt.ylabel("prefetch_factor")
    plt.xlabel("decision point")
    plt.title(
        f"Adaptive prefetch - {config.get('dataset')} ({config.get('model') or 'resnet18'})"
    )
    plt.grid(alpha=0.25)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_path = Path(output_dir) / (
        f"prefetch_{config.get('dataset')}_{config.get('model') or 'resnet18'}_"
        f"w{config.get('num_workers')}_pf{config.get('prefetch_factor', 2)}.png"
    )
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_batch_size_decisions(data, output_dir):
    config = data["config"]
    decisions = data.get("decisions", [])
    if not decisions:
        return None

    x = [f"E{entry['epoch']}B{entry['batch']}" for entry in decisions]
    y = [entry.get("new_batch_size", config.get("batch_size", 32)) for entry in decisions]

    plt.figure(figsize=(9, 4.8))
    plt.plot(x, y, marker="o", color="#ff7f0e")
    plt.ylabel("batch_size")
    plt.xlabel("decision point")
    plt.title(
        f"Adaptive batch size - {config.get('dataset')} ({config.get('model') or 'resnet18'})"
    )
    plt.grid(alpha=0.25)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_path = Path(output_dir) / (
        f"batch_size_{config.get('dataset')}_{config.get('model') or 'resnet18'}_"
        f"w{config.get('num_workers')}_pf{config.get('prefetch_factor', 2)}_"
        f"b{config.get('batch_size', 32)}.png"
    )
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_monitor_metric_decisions(data, output_dir, metric_key, ylabel, prefix, color):
    config = data["config"]
    decisions = data.get("decisions", [])
    if not decisions:
        return None

    points = []
    for entry in decisions:
        value = entry.get("monitor", {}).get(metric_key)
        if value is None:
            continue
        points.append((f"E{entry['epoch']}B{entry['batch']}", value))

    if not points:
        return None

    x = [point[0] for point in points]
    y = [point[1] for point in points]

    plt.figure(figsize=(9, 4.8))
    plt.plot(x, y, marker="o", color=color)
    plt.ylabel(ylabel)
    plt.xlabel("decision point")
    plt.title(
        f"{ylabel} - {config.get('dataset')} ({config.get('model') or 'resnet18'})"
    )
    plt.grid(alpha=0.25)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_path = Path(output_dir) / (
        f"{prefix}_{config.get('dataset')}_{config.get('model') or 'resnet18'}_"
        f"w{config.get('num_workers')}_pf{config.get('prefetch_factor', 2)}.png"
    )
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def load_json_files(results_dirs):
    json_files = []
    for results_dir in results_dirs:
        for path in sorted(Path(results_dir).glob("*.json")):
            with path.open() as handle:
                data = json.load(handle)
            json_files.append((path, data))
    return json_files


def select_latest_json_files(json_files):
    latest = {}
    for path, data in json_files:
        config = data.get("config", {})
        key = (
            config.get("dataset"),
            config.get("mode"),
            config.get("model") or "resnet18",
            config.get("num_workers"),
            config.get("batch_size", 32),
            config.get("prefetch_factor", 2),
            config.get("subset_fraction", 1.0),
            config.get("epochs"),
            config.get("max_batches"),
            config.get("experiment_tag", ""),
            config.get("repeat_index", 0),
            tuple(config.get("adaptive_targets", [])),
        )
        current = latest.get(key)
        if current is None or path.stat().st_mtime > current[0].stat().st_mtime:
            latest[key] = (path, data)
    return list(latest.values())


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    comparison_dir = output_dir / "comparison"
    decisions_dir = output_dir / "decisions"
    comparison_dir.mkdir(exist_ok=True)
    decisions_dir.mkdir(exist_ok=True)

    records = load_json_records(args.results_dirs)
    records = add_missing_log_records(records, args.logs_dirs)
    json_files = load_json_files(args.results_dirs)

    if args.latest_only:
        records = select_latest_records(records)
        json_files = select_latest_json_files(json_files)

    created = []
    datasets = args.datasets or ["slow", "cifar", "imagenet"]
    models_by_dataset = {
        "slow": ["resnet18"],
        "cifar": ["resnet18", "alexnet"],
        "imagenet": ["resnet18", "resnet101", "resnet152", "alexnet", "mobilenet", "shufflenet", "vgg19"],
    }

    for dataset in datasets:
        models = args.models or models_by_dataset.get(dataset, [])
        for model in models:
            for metric in [
                "throughput",
                "avg_data_time",
                "avg_cpu_utilization",
                "avg_gpu_utilization",
                "avg_instrumentation_time_per_batch",
                "overhead_ratio",
            ]:
                path = plot_metric(records, dataset, metric, comparison_dir, model=model)
                if path:
                    created.append(path)

    for path, data in json_files:
        config = data.get("config", {})
        if config.get("mode") != "adaptive":
            continue
        if config.get("dataset") not in set(datasets):
            continue
        if args.models and (config.get("model") or "resnet18") not in args.models:
            continue
        plot_path = plot_worker_decisions(data, decisions_dir)
        if plot_path:
            created.append(plot_path)
        plot_path = plot_prefetch_decisions(data, decisions_dir)
        if plot_path:
            created.append(plot_path)
        plot_path = plot_batch_size_decisions(data, decisions_dir)
        if plot_path:
            created.append(plot_path)
        plot_path = plot_monitor_metric_decisions(
            data,
            decisions_dir,
            "avg_gpu_utilization",
            "avg gpu utilization",
            "gpu_utilization",
            "#9467bd",
        )
        if plot_path:
            created.append(plot_path)
        plot_path = plot_monitor_metric_decisions(
            data,
            decisions_dir,
            "avg_cpu_utilization",
            "avg cpu utilization",
            "cpu_utilization",
            "#8c564b",
        )
        if plot_path:
            created.append(plot_path)

    print("Plots criados:")
    for path in sorted(set(created)):
        print(path)


if __name__ == "__main__":
    main()
