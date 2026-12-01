from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.output_tokens = Counter(
            "qwen_output_tokens", "Sampled tokens received from the worker.", registry=self.registry
        )
        self.ttft = Histogram(
            "qwen_time_to_first_token_seconds",
            "Time from API admission to the first sampled token at the API process.",
            registry=self.registry,
        )
        self.itl = Histogram(
            "qwen_inter_token_seconds",
            "Time between sampled tokens for the same request at the API process.",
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
