class AdaptiveController:
    def __init__(
        self,
        dataset_name="cifar",
        model_name="resnet18",
        enabled_targets=None,
        min_workers=1,
        max_workers=8,
        min_prefetch_factor=1,
        max_prefetch_factor=4,
        min_batch_size=32,
        max_batch_size=256,
        batch_size_step=32,
        increase_threshold=0.3,
        decrease_threshold=0.1,
        cpu_high_threshold=85.0,
        gpu_low_threshold=60.0,
        gpu_high_threshold=85.0,
        gpu_memory_low_watermark=0.6,
        gpu_memory_high_watermark=0.85,
        throughput_cv_threshold=0.2,
        data_time_cv_threshold=0.5,
        instability_guard_band=1.5,
        step=1,
    ):
        self.min_workers = min_workers
        self.max_workers = max_workers
        self.min_prefetch_factor = min_prefetch_factor
        self.max_prefetch_factor = max_prefetch_factor
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.batch_size_step = batch_size_step
        self.increase_threshold = increase_threshold
        self.decrease_threshold = decrease_threshold
        self.cpu_high_threshold = cpu_high_threshold
        self.gpu_low_threshold = gpu_low_threshold
        self.gpu_high_threshold = gpu_high_threshold
        self.gpu_memory_low_watermark = gpu_memory_low_watermark
        self.gpu_memory_high_watermark = gpu_memory_high_watermark
        self.throughput_cv_threshold = throughput_cv_threshold
        self.data_time_cv_threshold = data_time_cv_threshold
        self.instability_guard_band = instability_guard_band
        self.step = step
        self.dataset_name = dataset_name
        self.model_name = model_name
        self.enabled_targets = set(enabled_targets or {"workers", "prefetch_factor", "batch_size"})
        self.context_profile = self._build_context_profile()

    def _build_context_profile(self):
        profile = {
            "increase_threshold": self.increase_threshold,
            "decrease_threshold": self.decrease_threshold,
            "gpu_low_threshold": self.gpu_low_threshold,
            "gpu_high_threshold": self.gpu_high_threshold,
            "gpu_memory_low_watermark": self.gpu_memory_low_watermark,
            "gpu_memory_high_watermark": self.gpu_memory_high_watermark,
            "throughput_cv_threshold": self.throughput_cv_threshold,
            "data_time_cv_threshold": self.data_time_cv_threshold,
            "instability_guard_band": self.instability_guard_band,
            "label": f"{self.dataset_name}/{self.model_name}",
            "class": "default",
            "require_gpu_underutilized_for_worker_increase": False,
            "freeze_if_gpu_busy": False,
            "freeze_gpu_utilization_threshold": max(
                self.gpu_high_threshold, 90.0
            ),
            "freeze_data_ratio_threshold": self.decrease_threshold,
            "min_workers_on_compute_bound": self.min_workers,
        }

        if self.dataset_name == "imagenet":
            profile["data_time_cv_threshold"] += 0.1
            profile["instability_guard_band"] += 0.2

        if self.model_name == "resnet101":
            profile["increase_threshold"] *= 1.2
            profile["decrease_threshold"] *= 0.8
            profile["gpu_low_threshold"] -= 15.0
            profile["gpu_memory_low_watermark"] -= 0.1
            profile["gpu_memory_high_watermark"] -= 0.1
            profile["throughput_cv_threshold"] += 0.2
            profile["data_time_cv_threshold"] += 0.4
            profile["instability_guard_band"] = max(
                1.2, profile["instability_guard_band"] - 0.4
            )
            profile["label"] = f"{self.dataset_name}/resnet-heavy"
            profile["class"] = "heavy"
        elif self.model_name == "alexnet":
            profile["increase_threshold"] *= 0.8
            profile["decrease_threshold"] *= 1.2
            profile["gpu_low_threshold"] += 5.0
            profile["gpu_memory_low_watermark"] += 0.1
            profile["label"] = f"{self.dataset_name}/alexnet-light"
            profile["class"] = "light"
        elif self.model_name in {"mobilenet", "shufflenet"}:
            profile["class"] = "light"
            if self.model_name == "mobilenet":
                profile["increase_threshold"] *= 0.9
                profile["decrease_threshold"] *= 1.1
                profile["label"] = f"{self.dataset_name}/mobilenet-light"
            else:
                profile["increase_threshold"] *= 0.85
                profile["decrease_threshold"] *= 1.15
                profile["gpu_low_threshold"] += 5.0
                profile["label"] = f"{self.dataset_name}/shufflenet-light"
        elif self.model_name == "resnet18":
            profile["increase_threshold"] *= 0.95
            profile["decrease_threshold"] *= 1.05
            profile["gpu_low_threshold"] += 2.0
            profile["gpu_memory_low_watermark"] += 0.05
            profile["throughput_cv_threshold"] += 0.05
            profile["data_time_cv_threshold"] += 0.1
            profile["label"] = f"{self.dataset_name}/resnet18-intermediate"
            profile["class"] = "intermediate"
        elif self.model_name in {"resnet152", "vgg19"}:
            profile["increase_threshold"] *= 1.35
            profile["decrease_threshold"] *= 0.75
            profile["gpu_low_threshold"] -= 20.0
            profile["gpu_memory_low_watermark"] -= 0.1
            profile["gpu_memory_high_watermark"] -= 0.1
            profile["throughput_cv_threshold"] += 0.1
            profile["data_time_cv_threshold"] += 0.2
            profile["instability_guard_band"] += 0.3
            profile["label"] = f"{self.dataset_name}/heavy-compute"
            profile["class"] = "heavy"
            profile["require_gpu_underutilized_for_worker_increase"] = True
            profile["freeze_if_gpu_busy"] = True
            profile["freeze_gpu_utilization_threshold"] = max(
                profile["gpu_high_threshold"] + 5.0, 90.0
            )
            profile["freeze_data_ratio_threshold"] = (
                profile["increase_threshold"] * 0.9
            )
            profile["min_workers_on_compute_bound"] = min(
                self.max_workers,
                max(self.min_workers, 5),
            )

        return profile

    def _instability_guard(self, monitor_stats, data_ratio, direction):
        throughput_cv = monitor_stats.get("throughput_cv", 0.0)
        data_time_cv = monitor_stats.get("data_time_cv", 0.0)
        window_size = monitor_stats.get("window_size", 0)
        unstable = (
            throughput_cv > self.context_profile["throughput_cv_threshold"]
            or data_time_cv > self.context_profile["data_time_cv_threshold"]
        )
        if window_size < 2 or not unstable:
            return None

        if direction == "increase":
            strong_signal = (
                data_ratio
                >= self.context_profile["increase_threshold"]
                * self.context_profile["instability_guard_band"]
            )
        else:
            strong_signal = data_ratio <= (
                self.context_profile["decrease_threshold"]
                / self.context_profile["instability_guard_band"]
            )

        if strong_signal:
            return None

        return (
            "signal is unstable, delaying controller action "
            f"for profile {self.context_profile['label']} "
            f"(throughput_cv={throughput_cv:.3f}, data_time_cv={data_time_cv:.3f})"
        )

    def _gpu_memory_ratio(self, monitor_stats):
        total_memory = monitor_stats.get("avg_gpu_memory_total_mb")
        if total_memory in (None, 0):
            return None
        reserved_memory = monitor_stats.get("avg_gpu_memory_reserved_mb")
        used_memory = monitor_stats.get("avg_gpu_memory_used_mb")
        numerator = reserved_memory if reserved_memory is not None else used_memory
        if numerator is None:
            return None
        return numerator / total_memory

    def _can_increase_batch_size(self, current_batch_size, gpu_memory_ratio):
        if "batch_size" not in self.enabled_targets:
            return False
        if current_batch_size >= self.max_batch_size:
            return False
        if gpu_memory_ratio is None:
            return True
        return gpu_memory_ratio <= self.context_profile["gpu_memory_low_watermark"]

    def _can_increase_prefetch(self, current_prefetch_factor):
        if "prefetch_factor" not in self.enabled_targets:
            return False
        return current_prefetch_factor < self.max_prefetch_factor

    def _should_decrease_batch_size(self, current_batch_size, gpu_memory_ratio):
        if "batch_size" not in self.enabled_targets:
            return False
        if current_batch_size <= self.min_batch_size:
            return False
        if gpu_memory_ratio is None:
            return False
        return gpu_memory_ratio >= self.context_profile["gpu_memory_high_watermark"]

    def decide(self, current_workers, current_prefetch_factor, current_batch_size, monitor_stats):
        data_ratio = monitor_stats.get("data_ratio", 0.0)
        workers_active = current_workers > 0
        avg_cpu_utilization = monitor_stats.get("avg_cpu_utilization")
        avg_gpu_utilization = monitor_stats.get("avg_gpu_utilization")
        gpu_memory_ratio = self._gpu_memory_ratio(monitor_stats)
        cpu_is_busy = (
            avg_cpu_utilization is not None
            and avg_cpu_utilization >= self.cpu_high_threshold
        )
        gpu_is_busy = (
            avg_gpu_utilization is not None
            and avg_gpu_utilization >= self.context_profile["gpu_high_threshold"]
        )
        gpu_is_underutilized = (
            avg_gpu_utilization is not None
            and avg_gpu_utilization < self.context_profile["gpu_low_threshold"]
        )

        decision = {
            "action": "keep",
            "target": "none",
            "current_workers": current_workers,
            "new_workers": current_workers,
            "current_prefetch_factor": current_prefetch_factor,
            "new_prefetch_factor": current_prefetch_factor,
            "current_batch_size": current_batch_size,
            "new_batch_size": current_batch_size,
            "data_ratio": data_ratio,
            "reason": "ratio within thresholds",
        }

        if (
            self.context_profile["freeze_if_gpu_busy"]
            and avg_gpu_utilization is not None
            and avg_gpu_utilization
            >= self.context_profile["freeze_gpu_utilization_threshold"]
            and data_ratio <= self.context_profile["freeze_data_ratio_threshold"]
        ):
            decision["reason"] = (
                "heavy profile appears compute-bound and GPU-saturated, "
                "keeping configuration stable"
            )
            return decision

        if self._should_decrease_batch_size(current_batch_size, gpu_memory_ratio):
            new_batch_size = max(
                current_batch_size - self.batch_size_step,
                self.min_batch_size,
            )
            action = "decrease" if new_batch_size != current_batch_size else "keep"
            target = "batch_size" if action != "keep" else "none"
            reason = (
                "gpu memory pressure is high, reducing batch size "
                f"(ratio={gpu_memory_ratio:.3f})"
            )
            decision.update(
                {
                    "action": action,
                    "target": target,
                    "new_batch_size": new_batch_size,
                    "reason": reason,
                }
            )
            return decision

        if data_ratio > self.context_profile["increase_threshold"]:
            instability_reason = self._instability_guard(
                monitor_stats,
                data_ratio,
                direction="increase",
            )
            if instability_reason:
                decision["reason"] = instability_reason
                return decision
            if cpu_is_busy and workers_active and self._can_increase_prefetch(current_prefetch_factor):
                new_prefetch_factor = min(
                    current_prefetch_factor + self.step,
                    self.max_prefetch_factor,
                )
                action = "increase" if new_prefetch_factor != current_prefetch_factor else "keep"
                target = "prefetch_factor" if action != "keep" else "none"
                reason = "data ratio is high and CPU is busy, so prefetch is increased before adding workers"
                decision.update(
                    {
                        "action": action,
                        "target": target,
                        "new_prefetch_factor": new_prefetch_factor,
                        "reason": reason,
                    }
                )
            elif (
                "workers" in self.enabled_targets
                and current_workers < self.max_workers
                and (
                    not self.context_profile[
                        "require_gpu_underutilized_for_worker_increase"
                    ]
                    or gpu_is_underutilized
                )
            ):
                new_workers = min(current_workers + self.step, self.max_workers)
                action = "increase" if new_workers != current_workers else "keep"
                target = "workers" if action != "keep" else "none"
                if gpu_is_underutilized:
                    reason = "data pipeline is too slow and GPU appears underutilized"
                else:
                    reason = "data pipeline is too slow compared to batch time"
                decision.update(
                    {
                        "action": action,
                        "target": target,
                        "new_workers": new_workers,
                        "reason": reason,
                    }
                )
            elif workers_active and self._can_increase_prefetch(current_prefetch_factor):
                new_prefetch_factor = min(
                    current_prefetch_factor + self.step,
                    self.max_prefetch_factor,
                )
                action = "increase" if new_prefetch_factor != current_prefetch_factor else "keep"
                target = "prefetch_factor" if action != "keep" else "none"
                reason = "workers saturated, increasing prefetch depth"
                decision.update(
                    {
                        "action": action,
                        "target": target,
                        "new_prefetch_factor": new_prefetch_factor,
                        "reason": reason,
                    }
                )
            elif (
                gpu_is_underutilized
                and self._can_increase_batch_size(current_batch_size, gpu_memory_ratio)
            ):
                new_batch_size = min(
                    current_batch_size + self.batch_size_step,
                    self.max_batch_size,
                )
                action = "increase" if new_batch_size != current_batch_size else "keep"
                target = "batch_size" if action != "keep" else "none"
                if gpu_memory_ratio is None:
                    reason = "data pipeline remains slow and batch size can still grow"
                else:
                    reason = (
                        "data pipeline remains slow, workers/prefetch saturated, "
                        f"and GPU memory headroom allows larger batches (ratio={gpu_memory_ratio:.3f})"
                    )
                decision.update(
                    {
                        "action": action,
                        "target": target,
                        "new_batch_size": new_batch_size,
                        "reason": reason,
                    }
                )
            elif workers_active:
                decision["reason"] = (
                    "workers and prefetch are already saturated for the current profile"
                )
        elif data_ratio < self.context_profile["decrease_threshold"]:
            instability_reason = self._instability_guard(
                monitor_stats,
                data_ratio,
                direction="decrease",
            )
            if instability_reason:
                decision["reason"] = instability_reason
                return decision
            if (
                self.model_name == "resnet101"
                and gpu_is_underutilized
                and self._can_increase_batch_size(current_batch_size, gpu_memory_ratio)
            ):
                new_batch_size = min(
                    current_batch_size + self.batch_size_step,
                    self.max_batch_size,
                )
                action = "increase" if new_batch_size != current_batch_size else "keep"
                target = "batch_size" if action != "keep" else "none"
                if gpu_memory_ratio is None:
                    reason = (
                        "heavy model remains GPU-underutilized, increasing batch size "
                        "before reducing dataloader aggressiveness"
                    )
                else:
                    reason = (
                        "heavy model remains GPU-underutilized and memory headroom "
                        f"allows larger batches (ratio={gpu_memory_ratio:.3f})"
                    )
                decision.update(
                    {
                        "action": action,
                        "target": target,
                        "new_batch_size": new_batch_size,
                        "reason": reason,
                    }
                )
                return decision
            if (
                "prefetch_factor" in self.enabled_targets
                and gpu_is_busy
                and workers_active
                and current_prefetch_factor > self.min_prefetch_factor
            ):
                new_prefetch_factor = max(
                    current_prefetch_factor - self.step,
                    self.min_prefetch_factor,
                )
                action = "decrease" if new_prefetch_factor != current_prefetch_factor else "keep"
                target = "prefetch_factor" if action != "keep" else "none"
                reason = "GPU appears compute-bound, reducing prefetch overhead first"
                decision.update(
                    {
                        "action": action,
                        "target": target,
                        "new_prefetch_factor": new_prefetch_factor,
                        "reason": reason,
                    }
                )
            elif (
                "prefetch_factor" in self.enabled_targets
                and workers_active
                and current_prefetch_factor > self.min_prefetch_factor
            ):
                new_prefetch_factor = max(
                    current_prefetch_factor - self.step,
                    self.min_prefetch_factor,
                )
                action = "decrease" if new_prefetch_factor != current_prefetch_factor else "keep"
                target = "prefetch_factor" if action != "keep" else "none"
                reason = "data pipeline is underutilizing prefetch depth"
                decision.update(
                    {
                        "action": action,
                        "target": target,
                        "new_prefetch_factor": new_prefetch_factor,
                        "reason": reason,
                    }
                )
            elif "workers" in self.enabled_targets and current_workers < self.min_workers:
                new_workers = self.min_workers
                action = "increase" if new_workers != current_workers else "keep"
                target = "workers" if action != "keep" else "none"
                reason = "current workers below configured minimum"
                decision.update(
                    {
                        "action": action,
                        "target": target,
                        "new_workers": new_workers,
                        "reason": reason,
                    }
                )
            elif "workers" in self.enabled_targets:
                worker_floor = self.min_workers
                if gpu_is_busy:
                    worker_floor = max(
                        worker_floor,
                        self.context_profile["min_workers_on_compute_bound"],
                    )
                new_workers = max(current_workers - self.step, worker_floor)
                action = "decrease" if new_workers != current_workers else "keep"
                target = "workers" if action != "keep" else "none"
                if gpu_is_busy:
                    reason = "GPU appears compute-bound, so worker count is reduced"
                else:
                    reason = "data pipeline is underutilizing available workers"
                decision.update(
                    {
                        "action": action,
                        "target": target,
                        "new_workers": new_workers,
                        "reason": reason,
                    }
                )
            else:
                decision["reason"] = "decrease path active but worker adaptation is disabled"
        elif (
            gpu_is_underutilized
            and self._can_increase_batch_size(current_batch_size, gpu_memory_ratio)
        ):
            instability_reason = self._instability_guard(
                monitor_stats,
                data_ratio,
                direction="increase",
            )
            if instability_reason:
                decision["reason"] = instability_reason
                return decision
            new_batch_size = min(
                current_batch_size + self.batch_size_step,
                self.max_batch_size,
            )
            action = "increase" if new_batch_size != current_batch_size else "keep"
            target = "batch_size" if action != "keep" else "none"
            if gpu_memory_ratio is None:
                reason = "GPU appears underutilized, increasing batch size conservatively"
            else:
                reason = (
                    "GPU appears underutilized and memory headroom allows larger batches "
                    f"(ratio={gpu_memory_ratio:.3f})"
                )
            decision.update(
                {
                    "action": action,
                    "target": target,
                    "new_batch_size": new_batch_size,
                    "reason": reason,
                }
            )

        return decision
