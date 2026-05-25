import argparse
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models

from controller import AdaptiveController
from dataloader_factory import create_dataloader as build_dataloader
from dataset import SlowDataset, get_cifar10_dataset, get_imagenet_dataset
from hardware_monitor import HardwareMonitor
from metrics import MetricsLogger
from monitor import Monitor

IMAGENET_DEFAULT_DIR = Path(
    "/projects/F202500010HPCVLABUMINHO/uminhocp020/Projeto_CA/data/imagenet"
)
ADAPTIVE_TARGET_CHOICES = {"workers", "prefetch_factor", "batch_size"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar", "slow", "imagenet"], default="cifar")
    parser.add_argument("--mode", choices=["baseline", "adaptive"], default="adaptive")
    parser.add_argument(
        "--model",
        choices=[
            "resnet18",
            "resnet101",
            "resnet152",
            "alexnet",
            "mobilenet",
            "shufflenet",
            "vgg19",
        ],
        default="resnet18",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--min_batch_size", type=int, default=32)
    parser.add_argument("--max_batch_size", type=int, default=256)
    parser.add_argument("--batch_size_step", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--subset_fraction", type=float, default=1.0)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--imagenet_dir", type=Path, default=IMAGENET_DEFAULT_DIR)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--slow_size", type=int, default=10000)
    parser.add_argument("--slow_delay", type=float, default=0.01)
    parser.add_argument("--decision_interval", type=int, default=50)
    parser.add_argument("--monitor_history_size", type=int, default=50)
    parser.add_argument("--moving_avg_window", type=int, default=10)
    parser.add_argument("--min_workers", type=int, default=1)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--min_prefetch_factor", type=int, default=1)
    parser.add_argument("--max_prefetch_factor", type=int, default=4)
    parser.add_argument("--increase_threshold", type=float, default=0.3)
    parser.add_argument("--decrease_threshold", type=float, default=0.1)
    parser.add_argument("--cpu_high_threshold", type=float, default=85.0)
    parser.add_argument("--gpu_low_threshold", type=float, default=60.0)
    parser.add_argument("--gpu_high_threshold", type=float, default=85.0)
    parser.add_argument("--gpu_memory_low_watermark", type=float, default=0.6)
    parser.add_argument("--gpu_memory_high_watermark", type=float, default=0.85)
    parser.add_argument("--throughput_cv_threshold", type=float, default=0.2)
    parser.add_argument("--data_time_cv_threshold", type=float, default=0.5)
    parser.add_argument("--instability_guard_band", type=float, default=1.5)
    parser.add_argument("--collect_hardware_metrics", action="store_true")
    parser.add_argument("--gpu_query_interval", type=int, default=10)
    parser.add_argument(
        "--adaptive_targets",
        type=str,
        default="workers,prefetch_factor,batch_size",
        help="Comma-separated subset of: workers,prefetch_factor,batch_size",
    )
    parser.add_argument("--warmup_batches", type=int, default=0)
    parser.add_argument("--repeat_index", type=int, default=0)
    parser.add_argument("--experiment_tag", type=str, default="")
    return parser.parse_args()


def parse_adaptive_targets(raw_value):
    tokens = [token.strip() for token in raw_value.split(",") if token.strip()]
    if not tokens:
        return set()
    targets = set(tokens)
    invalid = targets - ADAPTIVE_TARGET_CHOICES
    if invalid:
        raise ValueError(
            "Invalid adaptive targets: "
            + ", ".join(sorted(invalid))
            + ". Valid values are: "
            + ", ".join(sorted(ADAPTIVE_TARGET_CHOICES))
        )
    return targets

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def setup_dataloader(args):
    if args.dataset == "cifar":
        dataset = get_cifar10_dataset(
            data_dir=str(args.data_dir),
            train=True,
            download=args.download
        )
    elif args.dataset == "imagenet":
        dataset = get_imagenet_dataset(
            data_dir=args.imagenet_dir,
            train=True,
            subset_fraction=args.subset_fraction,
        )
    else:
        dataset = SlowDataset(
            size=args.slow_size,
            delay=args.slow_delay
        )
    
    return build_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor
    )


def get_num_classes(dataset_name):
    if dataset_name == "imagenet":
        return 1000
    return 10


def build_model(model_name, num_classes):
    if model_name == "resnet18":
        return models.resnet18(num_classes=num_classes)
    if model_name == "resnet101":
        return models.resnet101(num_classes=num_classes)
    if model_name == "resnet152":
        return models.resnet152(num_classes=num_classes)
    if model_name == "alexnet":
        return models.alexnet(num_classes=num_classes)
    if model_name == "mobilenet":
        return models.mobilenet_v2(num_classes=num_classes)
    if model_name == "shufflenet":
        return models.shufflenet_v2_x1_0(num_classes=num_classes)
    if model_name == "vgg19":
        return models.vgg19(num_classes=num_classes)
    raise ValueError(f"Unsupported model: {model_name}")

def train(model, loader, device, args):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    logger = MetricsLogger(args)
    adaptive_enabled = args.mode == "adaptive"
    monitor = None
    controller = None
    hardware_monitor = HardwareMonitor(
        enabled=args.collect_hardware_metrics,
        gpu_query_interval=args.gpu_query_interval,
    )

    if adaptive_enabled:
        monitor = Monitor(
            history_size=args.monitor_history_size,
            moving_avg_window=args.moving_avg_window,
        )
        controller = AdaptiveController(
            dataset_name=args.dataset,
            model_name=args.model,
            enabled_targets=args.adaptive_targets,
            min_workers=args.min_workers,
            max_workers=args.max_workers,
            min_prefetch_factor=args.min_prefetch_factor,
            max_prefetch_factor=args.max_prefetch_factor,
            min_batch_size=args.min_batch_size,
            max_batch_size=args.max_batch_size,
            batch_size_step=args.batch_size_step,
            increase_threshold=args.increase_threshold,
            decrease_threshold=args.decrease_threshold,
            cpu_high_threshold=args.cpu_high_threshold,
            gpu_low_threshold=args.gpu_low_threshold,
            gpu_high_threshold=args.gpu_high_threshold,
            gpu_memory_low_watermark=args.gpu_memory_low_watermark,
            gpu_memory_high_watermark=args.gpu_memory_high_watermark,
            throughput_cv_threshold=args.throughput_cv_threshold,
            data_time_cv_threshold=args.data_time_cv_threshold,
            instability_guard_band=args.instability_guard_band,
        )

    current_workers = args.num_workers
    current_prefetch_factor = args.prefetch_factor
    current_batch_size = args.batch_size
    total_instrumentation_time = 0.0
    total_hardware_collect_time = 0.0
    total_monitor_update_time = 0.0
    total_controller_time = 0.0
    total_logger_time = 0.0
    total_dataloader_rebuild_time = 0.0
    measured_batches_global = 0
    global_batch_idx = 0
    print(
        f"A iniciar o treino: mode={args.mode} | "
        f"dataset={args.dataset} | model={args.model} | "
        f"workers={current_workers} | prefetch={current_prefetch_factor} | "
        f"batch_size={current_batch_size} | targets={','.join(sorted(args.adaptive_targets)) or 'none'} | "
        f"warmup_batches={args.warmup_batches} | repeat_index={args.repeat_index}"
    )

    for epoch in range(args.epochs):
        if adaptive_enabled and epoch > 0 and (
            args.batch_size != current_batch_size
            or
            args.num_workers != current_workers
            or args.prefetch_factor != current_prefetch_factor
        ):
            args.batch_size = current_batch_size
            args.num_workers = current_workers
            args.prefetch_factor = current_prefetch_factor
            rebuild_start = time.perf_counter()
            loader = setup_dataloader(args)
            rebuild_elapsed = time.perf_counter() - rebuild_start
            total_dataloader_rebuild_time += rebuild_elapsed
            print(
                f"[Controller] Recriado DataLoader para epoch {epoch} "
                f"com batch_size {current_batch_size}, {current_workers} workers "
                f"e prefetch {current_prefetch_factor}"
            )

        model.train()
        total_samples = 0
        total_data_time = 0
        total_batch_time = 0
        total_iteration_wall_time = 0
        total_epoch_overhead_time = 0
        processed_batches = 0

        end = time.time()
        for i, (images, labels) in enumerate(loader):
            iteration_start = time.perf_counter()
            data_time = time.time() - end

            start_compute = time.time()
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            compute_time = time.time() - start_compute
            batch_total_time = data_time + compute_time
            throughput = images.size(0) / batch_total_time if batch_total_time > 0 else 0.0
            hardware_collect_time = 0.0
            logger_time = 0.0
            monitor_time = 0.0
            controller_time = 0.0
            hardware_metrics = {}
            in_warmup = global_batch_idx < args.warmup_batches
            if not in_warmup:
                collect_start = time.perf_counter()
                hardware_metrics = hardware_monitor.collect(batch_idx=i)
                hardware_collect_time = time.perf_counter() - collect_start
                total_hardware_collect_time += hardware_collect_time

                log_batch_start = time.perf_counter()
                logger.log_batch(
                    epoch,
                    i,
                    data_time,
                    batch_total_time,
                    images.size(0),
                    hardware_metrics=hardware_metrics,
                    global_batch_idx=global_batch_idx,
                )
                logger_time += time.perf_counter() - log_batch_start

                if adaptive_enabled:
                    monitor_start = time.perf_counter()
                    monitor.update(
                        epoch,
                        i,
                        data_time,
                        batch_total_time,
                        throughput,
                        hardware_metrics=hardware_metrics,
                    )
                    monitor_time += time.perf_counter() - monitor_start

            if not in_warmup:
                total_samples += images.size(0)
                total_data_time += data_time
                total_batch_time += batch_total_time
                processed_batches += 1

            if i % 20 == 0:
                print(
                    f"E{epoch} B{i} | Loss: {loss.item():.4f} | "
                    f"Data: {data_time:.4f}s | Tput: {throughput:.2f} spl/s"
                )
                if in_warmup:
                    print(
                        f"    Warmup | global_batch={global_batch_idx} "
                        f"(< {args.warmup_batches})"
                    )
                elif args.collect_hardware_metrics:
                    print(
                        f"    HW | CPU: {hardware_metrics.get('cpu_utilization')}% | "
                        f"RAM: {hardware_metrics.get('ram_used_mb')} MB | "
                        f"GPU util: {hardware_metrics.get('gpu_utilization')}% | "
                        f"GPU mem: {hardware_metrics.get('gpu_memory_used_mb')} MB"
                    )

            if adaptive_enabled and processed_batches > 0 and processed_batches % args.decision_interval == 0:
                monitor_stats = monitor.moving_averages()
                decide_start = time.perf_counter()
                decision = controller.decide(
                    current_workers,
                    current_prefetch_factor,
                    current_batch_size,
                    monitor_stats,
                )
                controller_time += time.perf_counter() - decide_start
                log_decision_start = time.perf_counter()
                logger.log_decision(epoch, i, decision, monitor_stats)
                logger_time += time.perf_counter() - log_decision_start
                print(
                    f"[Monitor] E{epoch} B{i} | "
                    f"avg_data={monitor_stats['avg_data_time']:.4f}s | "
                    f"avg_batch={monitor_stats['avg_batch_time']:.4f}s | "
                    f"ratio={monitor_stats['data_ratio']:.4f} | "
                    f"tput_cv={monitor_stats['throughput_cv']:.3f} | "
                    f"data_cv={monitor_stats['data_time_cv']:.3f}"
                )
                if args.collect_hardware_metrics:
                    print(
                        f"[Monitor HW] avg_cpu={monitor_stats.get('avg_cpu_utilization')}% | "
                        f"avg_ram={monitor_stats.get('avg_ram_used_mb')} MB | "
                        f"avg_gpu={monitor_stats.get('avg_gpu_utilization')}% | "
                        f"avg_gpu_mem={monitor_stats.get('avg_gpu_memory_used_mb')} MB"
                    )
                print(
                    f"[Controller] action={decision['action']} | "
                    f"target={decision['target']} | "
                    f"batch_size {current_batch_size} -> {decision['new_batch_size']} | "
                    f"workers {current_workers} -> {decision['new_workers']} | "
                    f"prefetch {current_prefetch_factor} -> "
                    f"{decision['new_prefetch_factor']} | "
                    f"reason={decision['reason']}"
                )
                current_batch_size = decision["new_batch_size"]
                current_workers = decision["new_workers"]
                current_prefetch_factor = decision["new_prefetch_factor"]

            total_logger_time += logger_time
            total_monitor_update_time += monitor_time
            total_controller_time += controller_time
            iteration_wall_time = time.perf_counter() - iteration_start
            iteration_overhead_time = (
                hardware_collect_time + logger_time + monitor_time + controller_time
            )
            if not in_warmup:
                total_iteration_wall_time += iteration_wall_time
                total_epoch_overhead_time += iteration_overhead_time
                total_instrumentation_time += iteration_overhead_time
                measured_batches_global += 1

            end = time.time()
            global_batch_idx += 1

            if args.max_batches is not None and (i + 1) >= args.max_batches:
                print(f"[Run] Reached max_batches={args.max_batches}, ending epoch early")
                break

        summary = logger.log_epoch(
            epoch,
            total_samples,
            total_data_time,
            total_batch_time,
            processed_batches,
            total_iteration_wall_time=total_iteration_wall_time,
            total_overhead_time=total_epoch_overhead_time,
        )
        print(f"\n--- Fim da Época {epoch} ---")
        print(f"Média Data: {summary['avg_data_time']:.4f}s | Throughput: {summary['throughput']:.2f} spl/s\n")

    logger.log_overhead_summary(
        total_batches=measured_batches_global,
        total_instrumentation_time=total_instrumentation_time,
        total_hardware_collect_time=total_hardware_collect_time,
        total_monitor_update_time=total_monitor_update_time,
        total_controller_time=total_controller_time,
        total_logger_time=total_logger_time,
        total_dataloader_rebuild_time=total_dataloader_rebuild_time,
    )
    json_path = logger.save_json()
    return json_path

def main():
    args = parse_args()
    args.adaptive_targets = parse_adaptive_targets(args.adaptive_targets)
    device = get_device()

    model = build_model(
        model_name=args.model,
        num_classes=get_num_classes(args.dataset),
    ).to(device)

    loader = setup_dataloader(args)

    train(model, loader, device, args)

if __name__ == "__main__":
    main()


#metricas de gpu tambem usar e usar o dataset imagenet
    # usar resnet 101 e usar modelos como alexnet e mobilenet
    # d13235@di.uminho.pt
    # para a apresentração o problema que tinhamos, a solução da nossa arquitetura, resultados atuais e trabalho futuro.
