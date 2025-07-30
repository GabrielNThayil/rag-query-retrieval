"""
Logging configuration and utilities.
"""
import logging
import logging.handlers
import json
import sys
from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path

from app.config import get_settings


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields
        if hasattr(record, "extra_fields"):
            log_entry.update(record.extra_fields)
        
        # Add request ID if available
        if hasattr(record, "request_id"):
            log_entry["request_id"] = record.request_id
        
        # Add user ID if available
        if hasattr(record, "user_id"):
            log_entry["user_id"] = record.user_id
        
        return json.dumps(log_entry, default=str)


class ContextFilter(logging.Filter):
    """Filter to add context information to log records."""
    
    def __init__(self, context: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.context = context or {}
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Add context to log record."""
        for key, value in self.context.items():
            setattr(record, key, value)
        return True


def setup_logging() -> None:
    """Set up application logging configuration."""
    settings = get_settings()
    
    # Create root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.logging.level))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    
    if settings.logging.enable_json_logging:
        console_formatter = JSONFormatter()
    else:
        console_formatter = logging.Formatter(settings.logging.format)
    
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (if configured)
    if settings.logging.file_path:
        file_path = Path(settings.logging.file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.handlers.RotatingFileHandler(
            filename=settings.logging.file_path,
            maxBytes=settings.logging.max_file_size_mb * 1024 * 1024,
            backupCount=settings.logging.backup_count,
            encoding="utf-8"
        )
        
        if settings.logging.enable_json_logging:
            file_formatter = JSONFormatter()
        else:
            file_formatter = logging.Formatter(settings.logging.format)
        
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)
    
    # Set specific logger levels
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    logging.getLogger("fastapi").setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get a logger with the specified name."""
    return logging.getLogger(name)


class LoggerMixin:
    """Mixin class to add logging capabilities to other classes."""
    
    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class."""
        return logging.getLogger(self.__class__.__module__ + "." + self.__class__.__name__)


def log_function_call(func_name: str, args: Dict[str, Any], duration: Optional[float] = None):
    """Log function call with arguments and duration."""
    logger = get_logger("function_calls")
    
    log_data = {
        "function": func_name,
        "arguments": args,
    }
    
    if duration is not None:
        log_data["duration_seconds"] = duration
    
    logger.info("Function call", extra={"extra_fields": log_data})


def log_error(error: Exception, context: Optional[Dict[str, Any]] = None):
    """Log error with context information."""
    logger = get_logger("errors")
    
    log_data = {
        "error_type": type(error).__name__,
        "error_message": str(error),
    }
    
    if context:
        log_data["context"] = context
    
    logger.error("Error occurred", exc_info=error, extra={"extra_fields": log_data})


def log_performance_metric(metric_name: str, value: float, unit: str, tags: Optional[Dict[str, str]] = None):
    """Log performance metric."""
    logger = get_logger("performance")
    
    log_data = {
        "metric_name": metric_name,
        "value": value,
        "unit": unit,
    }
    
    if tags:
        log_data["tags"] = tags
    
    logger.info("Performance metric", extra={"extra_fields": log_data})


def log_token_usage(operation: str, tokens_used: int, cost_usd: float, model: str):
    """Log token usage and cost."""
    logger = get_logger("token_usage")
    
    log_data = {
        "operation": operation,
        "tokens_used": tokens_used,
        "cost_usd": cost_usd,
        "model": model,
    }
    
    logger.info("Token usage", extra={"extra_fields": log_data})