from prometheus_client import Counter, Gauge, Histogram

_LATENCY = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)

DECISIONS = Counter("fraudstream_decisions_total", "New decisions", ["decision", "degraded"])
REASONS = Counter("fraudstream_review_reasons_total", "Why payments were flagged", ["reason"])
DUPLICATES = Counter(
    "fraudstream_duplicate_events_total", "Events answered with an already saved decision"
)
DEAD_LETTERS = Counter("fraudstream_dead_letters_total", "Events sent to the DLQ", ["kind"])
REDIS_UP = Gauge("fraudstream_redis_up", "1 when the last Redis call worked, else 0")
DECIDE_SECONDS = Histogram(
    "fraudstream_decide_seconds", "Time to decide one batch", buckets=_LATENCY
)
END_TO_END_SECONDS = Histogram(
    "fraudstream_end_to_end_seconds",
    "Broker timestamp of the payment until its decision was acknowledged",
    buckets=_LATENCY,
)
LAG = Gauge("fraudstream_consumer_lag", "Messages waiting, as seen by this consumer", ["partition"])
COMMIT_FAILURES = Counter("fraudstream_commit_failures_total", "Offset commits that failed")
PSI = Gauge("fraudstream_feature_psi", "Drift of live data against training data", ["feature"])
HTTP_REQUESTS = Counter("fraudstream_http_requests_total", "HTTP requests", ["path", "status"])
HTTP_SECONDS = Histogram("fraudstream_http_seconds", "HTTP latency", ["path"], buckets=_LATENCY)
