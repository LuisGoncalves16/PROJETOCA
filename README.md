# Adaptive DataLoader Configuration for AI Training in HPC

This repository contains the final cleaned project export for our
adaptive `DataLoader` policy developed for deep learning training on
Deucalion.

The project dynamically adjusts:

- `num_workers`
- `prefetch_factor`
- `batch_size`

using runtime training metrics and hardware-level signals.

## Repository Structure

- `run_baseline.py`: main training entrypoint
- `controller.py`: adaptive control policy
- `monitor.py`: sliding-window aggregation and stability metrics
- `metrics.py`: JSON logging and per-run summaries
- `hardware_monitor.py`: CPU/GPU telemetry collection
- `dataset.py`: CIFAR-10, ImageNet, and synthetic slow dataset support
- `dataloader_factory.py`: `DataLoader` creation helpers
- `summarize_results.py`: aggregate JSON outputs into CSV
- `make_plots.py`: generate experiment plots from results/logs
- `make_paper_plots.py`: generate a cleaned subset of plots for the paper
- `test_dl.py`: smoke test for dataset and `DataLoader` setup
- `script_SLURM.sh`: Slurm wrapper for Deucalion execution
- `setup_deucalion.sh`: environment bootstrap script for Deucalion
- `submit_gpu_repeats.sh`: helper for repeated GPU runs
- `requirements.txt`: Python dependencies for local execution and plotting

Documentation:

- `docs/report_assets/`: exported figures from the project report and experiments

## Supported Models

- `alexnet`
- `mobilenet`
- `shufflenet`
- `resnet18`
- `resnet101`
- `resnet152`
- `vgg19`

## Main Features

- runtime adaptation of three `DataLoader` parameters
- context-aware profiles for light, intermediate, and heavy models
- instability guards based on throughput and data-time variation
- CPU/GPU/memory-aware decisions
- warmup-aware measurements
- repeated-run support through `repeat_index`
- JSON experiment logging and reproducible post-processing

## Requirements

Install dependencies locally with:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Locally

Synthetic smoke test:

```bash
python3 test_dl.py
```

Example adaptive run:

```bash
python3 run_baseline.py \
  --dataset slow \
  --mode adaptive \
  --model alexnet \
  --epochs 1 \
  --num_workers 4
```

Example ImageNet run:

```bash
python3 run_baseline.py \
  --dataset imagenet \
  --data_dir /path/to/imagenet \
  --mode adaptive \
  --model alexnet \
  --epochs 1 \
  --num_workers 4
```

## Running on Deucalion

Create the environment:

```bash
./setup_deucalion.sh
```

Run a smoke test through Slurm:

```bash
sbatch script_SLURM.sh --smoke-test
```

Run a training job:

```bash
sbatch script_SLURM.sh \
  --mode adaptive \
  --dataset imagenet \
  --model alexnet
```

Repeated runs:

```bash
sbatch --array=1-3 script_SLURM.sh \
  --mode adaptive \
  --dataset imagenet \
  --model alexnet
```

Important:

- `script_SLURM.sh` contains example `#SBATCH` defaults
- account, partition, and GPU options should be adjusted to the target allocation
- for ImageNet, the dataset path must exist and be passed with `--data_dir` if needed

## Reproducing Analysis

Summarize results:

```bash
python3 summarize_results.py --input_dir results --output_csv results_summary.csv
```

Generate plots:

```bash
python3 make_plots.py --results_dirs results --logs_dirs logs --output_dir plots
```

Generate the cleaned paper plots:

```bash
python3 make_paper_plots.py
```

## Notes

- The repository intentionally excludes large raw experiment archives from Deucalion.
- `docs/report_assets/` is auxiliary material and can be removed if you do not want to include report figures in the final delivery repository.
