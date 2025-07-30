from prometheus_client import Counter, Histogram
from opentelemetry import trace

REQUEST_COUNT = Counter('api_requests_total', 'Total API requests')
REQUEST_LATENCY = Histogram('api_request_latency_seconds', 'API request latency')

tracer = trace.get_tracer(__name__)

def record_request():
    REQUEST_COUNT.inc()

def record_latency(latency):
    REQUEST_LATENCY.observe(latency) 