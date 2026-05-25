import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


PLOTS = [
    {
        "filename": "paper_plot_campaign1_overhead.png",
        "title": "imagenet (alexnet)",
        "ylabel": "overhead per batch (ms)",
        "groups": [
            ("baseline_gpu", 4.303, 0.228, "#4c78a8"),
            ("workers_only", 4.612, 0.304, "#f58518"),
            ("prefetch_only", 4.584, 0.349, "#54a24b"),
            ("batch_only", 4.178, 0.319, "#e45756"),
            ("full_adaptive", 4.228, 0.190, "#b279a2"),
        ],
    },
    {
        "filename": "paper_plot_campaign1_alexnet_throughput.png",
        "title": "imagenet (alexnet)",
        "ylabel": "throughput (samples/s)",
        "groups": [
            ("baseline_gpu", 224.66, 2.01, "#4c78a8"),
            ("workers_only", 326.54, 9.25, "#f58518"),
            ("prefetch_only", 263.24, 2.85, "#54a24b"),
            ("batch_only", 261.59, 6.47, "#e45756"),
            ("full_adaptive", 358.31, 2.38, "#b279a2"),
        ],
    },
    {
        "filename": "paper_plot_campaign1_resnet101_throughput.png",
        "title": "imagenet (resnet101)",
        "ylabel": "throughput (samples/s)",
        "groups": [
            ("baseline_gpu", 233.47, 3.58, "#4c78a8"),
            ("workers_only", 216.89, 17.18, "#f58518"),
            ("prefetch_only", 226.18, 7.15, "#54a24b"),
            ("batch_only", 237.18, 8.88, "#e45756"),
            ("full_adaptive", 233.63, 2.54, "#b279a2"),
        ],
    },
    {
        "filename": "paper_plot_campaign2_mobilenet_throughput.png",
        "title": "imagenet (mobilenet)",
        "ylabel": "throughput (samples/s)",
        "groups": [
            ("baseline_gpu", 238.19, 4.48, "#4c78a8"),
            ("full_adaptive", 357.53, 3.37, "#b279a2"),
        ],
    },
    {
        "filename": "paper_plot_campaign2_resnet152_throughput.png",
        "title": "imagenet (resnet152)",
        "ylabel": "throughput (samples/s)",
        "groups": [
            ("baseline_gpu", 233.33, 18.07, "#4c78a8"),
            ("full_adaptive", 107.22, 23.75, "#b279a2"),
        ],
    },
    {
        "filename": "paper_plot_ctxv2_resnet152_throughput.png",
        "title": "imagenet (resnet152)",
        "ylabel": "throughput (samples/s)",
        "groups": [
            ("baseline_ctxv2", 232.06, 12.68, "#4c78a8"),
            ("full_ctxv2", 222.71, 7.49, "#b279a2"),
        ],
    },
    {
        "filename": "paper_plot_realnomax_alexnet_throughput.png",
        "title": "imagenet (alexnet)",
        "ylabel": "throughput (samples/s)",
        "groups": [
            ("baseline_realnomax", 396.67, 46.88, "#4c78a8"),
            ("full_realnomax", 611.11, 13.03, "#b279a2"),
        ],
    },
    {
        "filename": "paper_plot_realnomax_resnet101_throughput.png",
        "title": "imagenet (resnet101)",
        "ylabel": "throughput (samples/s)",
        "groups": [
            ("baseline_realnomax", 437.37, 1.19, "#4c78a8"),
            ("full_realnomax", 174.16, 5.07, "#b279a2"),
        ],
    },
]


def plot_definition(defn, out_dir):
    labels = [group[0] for group in defn["groups"]]
    values = [group[1] for group in defn["groups"]]
    errors = [group[2] for group in defn["groups"]]
    colors = [group[3] for group in defn["groups"]]

    plt.figure(figsize=(8.2, 4.8))
    bars = plt.bar(
        labels,
        values,
        color=colors,
        yerr=errors,
        capsize=6,
        ecolor="#333333",
    )
    plt.title(defn["title"])
    plt.ylabel(defn["ylabel"])
    plt.grid(axis="y", alpha=0.25)

    ymax = max(v + e for v, e in zip(values, errors))
    offset = ymax * 0.03 if ymax else 0.03
    top_padding = max(ymax * 0.16, offset * 5) if ymax else 0.2
    plt.ylim(0, ymax + top_padding)

    legend_items = []
    seen = set()
    for label, _, _, color in defn["groups"]:
        key = (label, color)
        if key in seen:
            continue
        seen.add(key)
        legend_items.append(Patch(color=color, label=label))
    plt.legend(
        handles=legend_items,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
    )

    for bar, value, error in zip(bars, values, errors):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + error + offset,
            f"{value:.2f}\n±{error:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            clip_on=False,
        )

    plt.subplots_adjust(bottom=0.16, right=0.78)
    plt.tight_layout()
    out_path = out_dir / defn["filename"]
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path


def main():
    out_dir = Path("paper_final_plots")
    out_dir.mkdir(exist_ok=True)
    created = [plot_definition(defn, out_dir) for defn in PLOTS]
    print("Plots criados:")
    for path in created:
        print(path)


if __name__ == "__main__":
    main()
