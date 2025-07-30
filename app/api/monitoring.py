"""
Health check and monitoring endpoints for the RAG system API.
"""
import logging
import time
import psutil
import asyncio
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, field

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import PlainTextResponse

from app.api.auth import optional_verify_token, User
from app.api.schemas import HealthResponse
from app.response.service import ResponseGenerationService
from app.config import get_settings

logger = logging.getLogger(__name__)

# Create router for monitoring endpoints
router = APIRouter(prefix="/monitoring", tags=["monitoring"])


@dataclass
class SystemMetrics:
    """System performance metrics."""
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    memory_total_mb: float
    disk_percent: float
    disk_used_gb: float
    disk_total_gb: float
    uptime_seconds: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ServiceMetrics:
    """Service-specific metrics."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    average_response_time: float = 0.0
    total_tokens_used: int = 0
    total_cost_usd: float = 0.0
    active_sessions: int = 0
    last_request_time: Optional[datetime] = None
    service_start_time: datetime = field(default_factory=datetime.utcnow)


class MetricsCollector:
    """Collects and manages system and service metrics."""
    
    def __init__(self):
        """Initialize metrics collector."""
        self.service_metrics = ServiceMetrics()
        self.request_times: List[float] = []
        self.max_request_history = 1000
        
        logger.info("Initialized metrics collector")
    
    def record_request(self, response_time: float, success: bool = True, tokens_used: int = 0, cost: float = 0.0):
        """
        Record a request for metrics.
        
        Args:
            response_time: Request response time in seconds
            success: Whether the request was successful
            tokens_used: Number of tokens used
            cost: Cost in USD
        """
        self.service_metrics.total_requests += 1
        
        if success:
            self.service_metrics.successful_requests += 1
        else:
            self.service_metrics.failed_requests += 1
        
        # Update response time tracking
        self.request_times.append(response_time)
        if len(self.request_times) > self.max_request_history:
            self.request_times.pop(0)
        
        # Calculate average response time
        if self.request_times:
            self.service_metrics.average_response_time = sum(self.request_times) / len(self.request_times)
        
        # Update token and cost tracking
        self.service_metrics.total_tokens_used += tokens_used
        self.service_metrics.total_cost_usd += cost
        self.service_metrics.last_request_time = datetime.utcnow()
    
    def get_system_metrics(self) -> SystemMetrics:
        """Get current system metrics."""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            memory_used_mb = memory.used / (1024 * 1024)
            memory_total_mb = memory.total / (1024 * 1024)
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_percent = (disk.used / disk.total) * 100
            disk_used_gb = disk.used / (1024 * 1024 * 1024)
            disk_total_gb = disk.total / (1024 * 1024 * 1024)
            
            # System uptime
            boot_time = psutil.boot_time()
            uptime_seconds = time.time() - boot_time
            
            return SystemMetrics(
                cpu_percent=cpu_percent,
                memory_percent=memory_percent,
                memory_used_mb=memory_used_mb,
                memory_total_mb=memory_total_mb,
                disk_percent=disk_percent,
                disk_used_gb=disk_used_gb,
                disk_total_gb=disk_total_gb,
                uptime_seconds=uptime_seconds
            )
            
        except Exception as e:
            logger.error(f"Error collecting system metrics: {e}")
            # Return default metrics on error
            return SystemMetrics(
                cpu_percent=0.0,
                memory_percent=0.0,
                memory_used_mb=0.0,
                memory_total_mb=0.0,
                disk_percent=0.0,
                disk_used_gb=0.0,
                disk_total_gb=0.0,
                uptime_seconds=0.0
            )
    
    def get_service_metrics(self) -> ServiceMetrics:
        """Get current service metrics."""
        return self.service_metrics
    
    def reset_metrics(self):
        """Reset service metrics."""
        self.service_metrics = ServiceMetrics()
        self.request_times = []
        logger.info("Reset service metrics")


# Global metrics collector
metrics_collector = MetricsCollector()


class HealthChecker:
    """Health checker for system dependencies."""
    
    def __init__(self):
        """Initialize health checker."""
        self.response_service = ResponseGenerationService()
        logger.info("Initialized health checker")
    
    async def check_response_service(self) -> Dict[str, Any]:
        """Check response service health."""
        try:
            health = self.response_service.health_check()
            
            return {
                "status": "healthy" if all(health.values()) else "degraded",
                "details": health,
                "timestamp": datetime.utcnow().isoformat()
            }
        except Exception as e:
            logger.error(f"Response service health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
    
    async def check_external_dependencies(self) -> Dict[str, Any]:
        """Check external dependencies."""
        dependencies = {}
        
        # Check OpenAI API (mock check)
        try:
            # In production, this would make an actual API call
            dependencies["openai"] = {
                "status": "healthy",
                "response_time_ms": 50,
                "timestamp": datetime.utcnow().isoformat()
            }
        except Exception as e:
            dependencies["openai"] = {
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        
        # Check Pinecone (mock check)
        try:
            # In production, this would make an actual API call
            dependencies["pinecone"] = {
                "status": "healthy",
                "response_time_ms": 30,
                "timestamp": datetime.utcnow().isoformat()
            }
        except Exception as e:
            dependencies["pinecone"] = {
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        
        return dependencies
    
    async def comprehensive_health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check."""
        try:
            # Check response service
            service_health = await self.check_response_service()
            
            # Check external dependencies
            external_deps = await self.check_external_dependencies()
            
            # Get system metrics
            system_metrics = metrics_collector.get_system_metrics()
            
            # Determine overall health
            service_healthy = service_health["status"] == "healthy"
            deps_healthy = all(
                dep["status"] == "healthy" 
                for dep in external_deps.values()
            )
            system_healthy = (
                system_metrics.cpu_percent < 90 and 
                system_metrics.memory_percent < 90 and 
                system_metrics.disk_percent < 90
            )
            
            overall_healthy = service_healthy and deps_healthy and system_healthy
            
            return {
                "status": "healthy" if overall_healthy else "degraded",
                "timestamp": datetime.utcnow().isoformat(),
                "version": "1.0.0",
                "service": service_health,
                "dependencies": external_deps,
                "system": {
                    "cpu_percent": system_metrics.cpu_percent,
                    "memory_percent": system_metrics.memory_percent,
                    "disk_percent": system_metrics.disk_percent,
                    "uptime_hours": system_metrics.uptime_seconds / 3600
                }
            }
            
        except Exception as e:
            logger.error(f"Comprehensive health check failed: {e}")
            return {
                "status": "unhealthy",
                "timestamp": datetime.utcnow().isoformat(),
                "error": str(e)
            }


# Global health checker
health_checker = HealthChecker()


@router.get("/health", response_model=HealthResponse)
async def detailed_health_check(user: Optional[User] = Depends(optional_verify_token)):
    """
    Detailed health check endpoint.
    
    Args:
        user: Optional authenticated user
        
    Returns:
        HealthResponse: Detailed health information
    """
    try:
        health_data = await health_checker.comprehensive_health_check()
        
        return HealthResponse(
            status=health_data["status"],
            timestamp=health_data["timestamp"],
            version=health_data["version"],
            dependencies=health_data.get("dependencies", {})
        )
        
    except Exception as e:
        logger.error(f"Health check endpoint failed: {e}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.utcnow().isoformat(),
            version="1.0.0",
            dependencies={"error": "Health check failed"}
        )


@router.get("/health/live")
async def liveness_probe():
    """
    Kubernetes liveness probe endpoint.
    
    Returns:
        Dict: Simple liveness status
    """
    return {"status": "alive", "timestamp": datetime.utcnow().isoformat()}


@router.get("/health/ready")
async def readiness_probe():
    """
    Kubernetes readiness probe endpoint.
    
    Returns:
        Dict: Readiness status with basic checks
    """
    try:
        # Basic readiness checks
        service_health = await health_checker.check_response_service()
        ready = service_health["status"] in ["healthy", "degraded"]
        
        if ready:
            return {
                "status": "ready",
                "timestamp": datetime.utcnow().isoformat()
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service not ready"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Readiness probe failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Readiness check failed"
        )


@router.get("/metrics")
async def get_metrics(user: Optional[User] = Depends(optional_verify_token)):
    """
    Get system and service metrics.
    
    Args:
        user: Optional authenticated user
        
    Returns:
        Dict: System and service metrics
    """
    try:
        system_metrics = metrics_collector.get_system_metrics()
        service_metrics = metrics_collector.get_service_metrics()
        
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "system": {
                "cpu_percent": system_metrics.cpu_percent,
                "memory_percent": system_metrics.memory_percent,
                "memory_used_mb": system_metrics.memory_used_mb,
                "memory_total_mb": system_metrics.memory_total_mb,
                "disk_percent": system_metrics.disk_percent,
                "disk_used_gb": system_metrics.disk_used_gb,
                "disk_total_gb": system_metrics.disk_total_gb,
                "uptime_seconds": system_metrics.uptime_seconds
            },
            "service": {
                "total_requests": service_metrics.total_requests,
                "successful_requests": service_metrics.successful_requests,
                "failed_requests": service_metrics.failed_requests,
                "success_rate": (
                    service_metrics.successful_requests / service_metrics.total_requests
                    if service_metrics.total_requests > 0 else 0.0
                ),
                "average_response_time": service_metrics.average_response_time,
                "total_tokens_used": service_metrics.total_tokens_used,
                "total_cost_usd": service_metrics.total_cost_usd,
                "active_sessions": service_metrics.active_sessions,
                "last_request_time": (
                    service_metrics.last_request_time.isoformat()
                    if service_metrics.last_request_time else None
                ),
                "uptime_seconds": (
                    datetime.utcnow() - service_metrics.service_start_time
                ).total_seconds()
            }
        }
        
    except Exception as e:
        logger.error(f"Metrics endpoint failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to collect metrics"
        )


@router.get("/metrics/prometheus", response_class=PlainTextResponse)
async def prometheus_metrics(user: Optional[User] = Depends(optional_verify_token)):
    """
    Prometheus-compatible metrics endpoint.
    
    Args:
        user: Optional authenticated user
        
    Returns:
        PlainTextResponse: Prometheus format metrics
    """
    try:
        system_metrics = metrics_collector.get_system_metrics()
        service_metrics = metrics_collector.get_service_metrics()
        
        # Generate Prometheus format metrics
        prometheus_output = []
        
        # System metrics
        prometheus_output.extend([
            f"# HELP system_cpu_percent CPU usage percentage",
            f"# TYPE system_cpu_percent gauge",
            f"system_cpu_percent {system_metrics.cpu_percent}",
            "",
            f"# HELP system_memory_percent Memory usage percentage",
            f"# TYPE system_memory_percent gauge",
            f"system_memory_percent {system_metrics.memory_percent}",
            "",
            f"# HELP system_disk_percent Disk usage percentage",
            f"# TYPE system_disk_percent gauge",
            f"system_disk_percent {system_metrics.disk_percent}",
            "",
            f"# HELP system_uptime_seconds System uptime in seconds",
            f"# TYPE system_uptime_seconds counter",
            f"system_uptime_seconds {system_metrics.uptime_seconds}",
            ""
        ])
        
        # Service metrics
        prometheus_output.extend([
            f"# HELP http_requests_total Total HTTP requests",
            f"# TYPE http_requests_total counter",
            f"http_requests_total {service_metrics.total_requests}",
            "",
            f"# HELP http_requests_successful_total Successful HTTP requests",
            f"# TYPE http_requests_successful_total counter",
            f"http_requests_successful_total {service_metrics.successful_requests}",
            "",
            f"# HELP http_requests_failed_total Failed HTTP requests",
            f"# TYPE http_requests_failed_total counter",
            f"http_requests_failed_total {service_metrics.failed_requests}",
            "",
            f"# HELP http_request_duration_seconds Average HTTP request duration",
            f"# TYPE http_request_duration_seconds gauge",
            f"http_request_duration_seconds {service_metrics.average_response_time}",
            "",
            f"# HELP tokens_used_total Total tokens used",
            f"# TYPE tokens_used_total counter",
            f"tokens_used_total {service_metrics.total_tokens_used}",
            "",
            f"# HELP cost_usd_total Total cost in USD",
            f"# TYPE cost_usd_total counter",
            f"cost_usd_total {service_metrics.total_cost_usd}",
            ""
        ])
        
        return "\n".join(prometheus_output)
        
    except Exception as e:
        logger.error(f"Prometheus metrics endpoint failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate Prometheus metrics"
        )


@router.post("/metrics/reset")
async def reset_metrics(user: Optional[User] = Depends(optional_verify_token)):
    """
    Reset service metrics (for testing/debugging).
    
    Args:
        user: Optional authenticated user
        
    Returns:
        Dict: Reset confirmation
    """
    try:
        metrics_collector.reset_metrics()
        
        return {
            "status": "success",
            "message": "Service metrics reset",
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Metrics reset failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to reset metrics"
        )


@router.get("/status")
async def service_status():
    """
    Simple service status endpoint.
    
    Returns:
        Dict: Basic service status
    """
    return {
        "service": "RAG System API",
        "status": "running",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat()
    }