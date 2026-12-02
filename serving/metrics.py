from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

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


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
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
                ("free_pages", "qwen_free_pages", "Available KV pages."),
            ]
        }
