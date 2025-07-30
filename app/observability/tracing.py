"""
Distributed tracing implementation using OpenTelemetry.
"""
import logging
import time
import functools
from typing import Optional, Dict, Any, Callable
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.exporter.jaeger.thrift import JaegerExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry.instrumentation.logging import LoggingInstrumentor
from opentelemetry.sdk.resources import Resource

from app.config import get_settings

logger = logging.getLogger(__name__)


class TracingService:
    """Service for managing distributed tracing."""
    
    def __init__(self):
        """Initialize tracing service."""
        self.settings = get_settings()
        self.tracer_provider: Optional[TracerProvider] = None
        self.tracer: Optional[trace.Tracer] = None
        self.initialized = False
        
    def initialize(self, service_name: str = "rag-system") -> None:
        """
        Initialize OpenTelemetry tracing.
        
        Args:
            service_name: Name of the service for tracing
        """
        try:
            # Create resource with service information
            resource = Resource.create({
                "service.name": service_name,
                "service.version": "1.0.0",
                "service.instance.id": f"{service_name}-instance-1"
            })
            
            # Create tracer provider
            self.tracer_provider = TracerProvider(resource=resource)
            trace.set_tracer_provider(self.tracer_provider)
            
            # Configure Jaeger exporter if enabled
            if hasattr(self.settings.observability, 'jaeger_endpoint'):
                jaeger_exporter = JaegerExporter(
                    agent_host_name=getattr(self.settings.observability, 'jaeger_host', 'localhost'),
                    agent_port=getattr(self.settings.observability, 'jaeger_port', 6831),
                )
                
                # Add batch span processor
                span_processor = BatchSpanProcessor(jaeger_exporter)
                self.tracer_provider.add_span_processor(span_processor)
                
                logger.info("Jaeger tracing configured")
            
            # Get tracer
            self.tracer = trace.get_tracer(__name__)
            
            # Instrument FastAPI
            FastAPIInstrumentor.instrument()
            
            # Instrument requests
            RequestsInstrumentor().instrument()
            
            # Instrument logging
            LoggingInstrumentor().instrument()
            
            self.initialized = True
            logger.info(f"Distributed tracing initialized for service: {service_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize tracing: {e}")
            self.initialized = False
    
    def get_tracer(self) -> Optional[trace.Tracer]:
        """
        Get the tracer instance.
        
        Returns:
            Optional[trace.Tracer]: Tracer if initialized, None otherwise
        """
        return self.tracer
    
    @contextmanager
    def start_span(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        """
        Context manager for creating spans.
        
        Args:
            name: Span name
            attributes: Optional span attributes
            
        Yields:
            Span: OpenTelemetry span
        """
        if not self.initialized or not self.tracer:
            # If tracing not initialized, yield a no-op context
            yield None
            return
        
        with self.tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    span.set_attribute(key, value)
            yield span
    
    def add_span_event(self, span, name: str, attributes: Optional[Dict[str, Any]] = None):
        """
        Add an event to a span.
        
        Args:
            span: OpenTelemetry span
            name: Event name
            attributes: Optional event attributes
        """
        if span and self.initialized:
            span.add_event(name, attributes or {})
    
    def set_span_error(self, span, error: Exception):
        """
        Mark span as error and add error information.
        
        Args:
            span: OpenTelemetry span
            error: Exception that occurred
        """
        if span and self.initialized:
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(error)))
            span.set_attribute("error.type", type(error).__name__)
            span.set_attribute("error.message", str(error))
    
    def trace_function(self, span_name: Optional[str] = None, attributes: Optional[Dict[str, Any]] = None):
        """
        Decorator for tracing function calls.
        
        Args:
            span_name: Optional custom span name
            attributes: Optional span attributes
            
        Returns:
            Decorator function
        """
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                name = span_name or f"{func.__module__}.{func.__name__}"
                
                with self.start_span(name, attributes) as span:
                    try:
                        if span:
                            span.set_attribute("function.name", func.__name__)
                            span.set_attribute("function.module", func.__module__)
                        
                        result = func(*args, **kwargs)
                        
                        if span:
                            span.set_attribute("function.result_type", type(result).__name__)
                        
                        return result
                        
                    except Exception as e:
                        if span:
                            self.set_span_error(span, e)
                        raise
            
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                name = span_name or f"{func.__module__}.{func.__name__}"
                
                with self.start_span(name, attributes) as span:
                    try:
                        if span:
                            span.set_attribute("function.name", func.__name__)
                            span.set_attribute("function.module", func.__module__)
                        
                        result = await func(*args, **kwargs)
                        
                        if span:
                            span.set_attribute("function.result_type", type(result).__name__)
                        
                        return result
                        
                    except Exception as e:
                        if span:
                            self.set_span_error(span, e)
                        raise
            
            # Return appropriate wrapper based on function type
            import asyncio
            if asyncio.iscoroutinefunction(func):
                return async_wrapper
            else:
                return sync_wrapper
        
        return decorator
    
    def get_current_span(self):
        """
        Get the current active span.
        
        Returns:
            Current span or None
        """
        if not self.initialized:
            return None
        return trace.get_current_span()
    
    def get_trace_id(self) -> Optional[str]:
        """
        Get the current trace ID.
        
        Returns:
            Optional[str]: Trace ID if available
        """
        if not self.initialized:
            return None
        
        span = self.get_current_span()
        if span and span.get_span_context().is_valid:
            return format(span.get_span_context().trace_id, '032x')
        return None
    
    def get_span_id(self) -> Optional[str]:
        """
        Get the current span ID.
        
        Returns:
            Optional[str]: Span ID if available
        """
        if not self.initialized:
            return None
        
        span = self.get_current_span()
        if span and span.get_span_context().is_valid:
            return format(span.get_span_context().span_id, '016x')
        return None
    
    def shutdown(self):
        """Shutdown tracing service."""
        if self.tracer_provider:
            self.tracer_provider.shutdown()
            logger.info("Tracing service shutdown complete")


# Global tracing service instance
tracing_service = TracingService()


def initialize_tracing(service_name: str = "rag-system"):
    """
    Initialize distributed tracing.
    
    Args:
        service_name: Name of the service
    """
    tracing_service.initialize(service_name)


def get_tracer() -> Optional[trace.Tracer]:
    """
    Get the global tracer instance.
    
    Returns:
        Optional[trace.Tracer]: Tracer if available
    """
    return tracing_service.get_tracer()


def trace_function(span_name: Optional[str] = None, attributes: Optional[Dict[str, Any]] = None):
    """
    Decorator for tracing function calls.
    
    Args:
        span_name: Optional custom span name
        attributes: Optional span attributes
        
    Returns:
        Decorator function
    """
    return tracing_service.trace_function(span_name, attributes)


@contextmanager
def start_span(name: str, attributes: Optional[Dict[str, Any]] = None):
    """
    Context manager for creating spans.
    
    Args:
        name: Span name
        attributes: Optional span attributes
        
    Yields:
        Span: OpenTelemetry span
    """
    with tracing_service.start_span(name, attributes) as span:
        yield span


def add_span_event(span, name: str, attributes: Optional[Dict[str, Any]] = None):
    """
    Add an event to a span.
    
    Args:
        span: OpenTelemetry span
        name: Event name
        attributes: Optional event attributes
    """
    tracing_service.add_span_event(span, name, attributes)


def set_span_error(span, error: Exception):
    """
    Mark span as error and add error information.
    
    Args:
        span: OpenTelemetry span
        error: Exception that occurred
    """
    tracing_service.set_span_error(span, error)


def get_current_trace_id() -> Optional[str]:
    """
    Get the current trace ID.
    
    Returns:
        Optional[str]: Trace ID if available
    """
    return tracing_service.get_trace_id()


def get_current_span_id() -> Optional[str]:
    """
    Get the current span ID.
    
    Returns:
        Optional[str]: Span ID if available
    """
    return tracing_service.get_span_id()


def shutdown_tracing():
    """Shutdown tracing service."""
    tracing_service.shutdown()