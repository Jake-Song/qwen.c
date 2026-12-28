from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, ProcessCollector
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

LATENCY_BUCKETS = (
    0.0001,
    0.0005,
    0.001,
    0.005,
    0.01,
    0.015,
    0.02,
    0.025,
    0.035,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.25,
    0.35,
    0.5,
    0.75,
    1,
    1.5,
    2,
    2.5,
    3,
    5,
    7.5,
    10,
    15,
    20,
    30,
    45,
    60,
    90,
    120,
    180,
)


class WorkerCollector:
    """Expose the cumulative counters of the latest worker stats reply."""

    def __init__(self):
        self.stats = None

    def collect(self):
        stats = self.stats
        if stats is None:
            return

        def counter(name, documentation, label, values):
            family = CounterMetricFamily(name, documentation, labels=[label] if label else [])
            for key, value in values.items():
                family.add_metric([key] if label else [], value)
            return family

        yield counter(
            "qwen_worker_steps",
            "Engine steps by batch kind: decode rows only, decode plus prompt rows, prompt only.",
            "kind",
            stats["steps"],
        )
        if pipeline := stats.get("pipeline"):
            yield counter(
                "qwen_worker_batch_plans",
                "Next batches prepared during target execution and committed later.",
                "phase",
                {"built": pipeline["plans_built"], "used": pipeline["plans_used"]},
            )
        yield counter(
            "qwen_worker_engine_seconds",
            "Wall time for target execution, overlapped planning and MTP submission.",
            "kind",
            stats["engine_seconds"],
        )
        yield counter(
            "qwen_worker_host_seconds",
            "Busy serving-loop time outside the engine: batch choice and admission, token "
            "event handoff including a full output queue, and command handling.",
            "phase",
            stats["host_seconds"],
        )
        yield counter(
            "qwen_worker_rows",
            "Rows processed by the engine: decode anchors, MTP draft verification and prompt.",
            "kind",
            stats["rows"],
        )
        yield counter(
            "qwen_worker_output_tokens",
            "Tokens emitted by the worker.",
            None,
            {"": stats["output_tokens"]},
        )
        for key, description in (
            ("preemptions", "Requests suspended to reclaim KV blocks."),
            ("recomputed_tokens", "Previously processed input rows replayed after preemption."),
        ):
            if key in stats:
                yield counter(f"qwen_worker_{key}", description, None, {"": stats[key]})
        if prefix := stats.get("prefix_cache"):
            for key in ("hits", "cached_tokens", "evictions"):
                yield counter(
                    f"qwen_worker_prefix_cache_{key}", f"Prefix cache {key} since worker start.",
                    None, {"": prefix[key]},
                )
            entries = GaugeMetricFamily(
                "qwen_worker_prefix_cache_entries", "Reusable prompt boundaries."
            )
            entries.add_metric([], prefix["entries"])
            yield entries
            if "gdn_blocks" in prefix:
                labels = ["attention", *(f"gdn_{i}" for i in range(len(prefix["gdn_blocks"])))]
                blocks = GaugeMetricFamily(
                    "qwen_worker_prefix_cache_blocks",
                    "Resident prefix blocks by group.",
                    labels=["group"],
                )
                for label, value in zip(
                    labels, [prefix["attention_blocks"], *prefix["gdn_blocks"]]
                ):
                    blocks.add_metric([label], value)
                yield blocks
                yield counter(
                    "qwen_worker_prefix_cache_group_evictions",
                    "Prefix blocks evicted by group.",
                    "group",
                    dict(zip(labels, [prefix["attention_evictions"], *prefix["gdn_evictions"]])),
                )
        mtp = stats["mtp"]
        yield counter(
            "qwen_worker_mtp_verifications",
            "Decode segments that verified MTP drafts.",
            None,
            {"": mtp["verification_rounds"]},
        )
        for outcome in ("proposed", "eligible", "accepted"):
            values = mtp[f"{outcome}_by_depth"][: mtp["depth"]]
            yield counter(
                f"qwen_worker_mtp_{outcome}",
                f"MTP draft tokens {outcome} at each draft depth.",
                "depth",
                {str(depth): value for depth, value in enumerate(values)},
            )
        graphs = stats["cuda_graphs"]
        yield counter(
            "qwen_worker_graph_launches",
            "Steps and drafts by launch mode: captured into, replayed from or without a CUDA graph.",
            "mode",
            {
                "capture": graphs["captures"],
                "replay": graphs["replays"],
                "direct": graphs["direct"],
            },
        )
        yield counter(
            "qwen_worker_graph_evictions",
            "CUDA graphs dropped to make room in the cache.",
            None,
            {"": graphs["evictions"]},
        )
        yield counter(
            "qwen_worker_graph_capture_seconds",
            "Host time capturing and instantiating CUDA graphs.",
            None,
            {"": graphs["capture_seconds"]},
        )
        cached = GaugeMetricFamily("qwen_worker_graphs_cached", "CUDA graphs held by the worker.")
        cached.add_metric([], graphs["cached"])
        yield cached

        mixed = stats.get("mixed_cuda_graphs")
        if mixed is not None:
            yield counter(
                "qwen_worker_mixed_graph_launches",
                "Non-GDN fragments of mixed steps by CUDA graph launch mode.",
                "mode",
                {"capture": mixed["captures"], "replay": mixed["replays"], "direct": mixed["direct"]},
            )
            yield counter(
                "qwen_worker_mixed_graph_evictions",
                "Mixed CUDA graph shape buckets dropped to make room.",
                None,
                {"": mixed["evictions"]},
            )
            yield counter(
                "qwen_worker_mixed_graph_capture_seconds",
                "Host time capturing and instantiating mixed CUDA graph fragments.",
                None,
                {"": mixed["capture_seconds"]},
            )
            buckets = GaugeMetricFamily(
                "qwen_worker_mixed_graph_buckets_cached", "CUDA graph shape buckets held across mixed caches."
            )
            buckets.add_metric([], mixed["cached"])
            yield buckets


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        # CPU time and memory of the API process (Linux /proc).
        ProcessCollector(registry=self.registry)
        self.worker = WorkerCollector()
        self.registry.register(self.worker)
        self.loop_lag = Histogram(
            "qwen_api_event_loop_lag_seconds",
            "Delay of a periodic API event loop wakeup beyond its scheduled time.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.output_tokens = Counter(
            "qwen_output_tokens", "Sampled tokens received from the worker.", registry=self.registry
        )
        self.ttft = Histogram(
            "qwen_time_to_first_token_seconds",
            "Time from API admission to the first sampled token at the API process.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.itl = Histogram(
            "qwen_inter_token_seconds",
            "Time between sampled tokens for the same request at the API process.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.queue_time = Histogram(
            "qwen_queue_wait_seconds",
            "Time from native waiting queue entry until selection for GPU slot admission.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.rejections = Counter(
            "qwen_rejected_requests",
            "Requests rejected with HTTP 429.",
            ["reason"],
            registry=self.registry,
        )
        self.ready = Gauge("qwen_worker_ready", "GPU worker readiness.", registry=self.registry)
        self.gauges = {
            key: Gauge(name, description, registry=self.registry)
            for key, name, description in [
                ("waiting", "qwen_requests_waiting", "Requests waiting in the native scheduler."),
                ("running", "qwen_requests_running", "Requests occupying GPU slots."),
                ("free_slots", "qwen_free_slots", "Available recurrent state slots."),
                (
                    "free_pages",
                    "qwen_free_pages",
                    "Unhashed free pages in the shared attention and GDN pool.",
                ),
            ]
        }
