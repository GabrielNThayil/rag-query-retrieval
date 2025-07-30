"""
Graceful degradation capabilities for service failures.
"""
import logging
import asyncio
from typing import Optional, Any, Callable, Dict, List, Union
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ServiceStatus(Enum):
    """Service status levels."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


@dataclass
class FallbackConfig:
    """Configuration for fallback behavior."""
    enable_fallback: bool = True
    fallback_timeout: float = 5.0
    partial_results_threshold: float = 0.5  # Minimum fraction of results to accept
    max_degraded_results: int = 3  # Maximum results when degraded


class GracefulDegradationManager:
    """Manager for graceful degradation of services."""
    
    def __init__(self):
        """Initialize degradation manager."""
        self.service_status: Dict[str, ServiceStatus] = {}
        self.fallback_handlers: Dict[str, Callable] = {}
        self.config = FallbackConfig()
    
    def register_service(self, service_name: str, status: ServiceStatus = ServiceStatus.HEALTHY):
        """
        Register a service with its status.
        
        Args:
            service_name: Name of the service
            status: Current service status
        """
        self.service_status[service_name] = status
        logger.info(f"Registered service '{service_name}' with status: {status.value}")
    
    def update_service_status(self, service_name: str, status: ServiceStatus):
        """
        Update service status.
        
        Args:
            service_name: Name of the service
            status: New service status
        """
        old_status = self.service_status.get(service_name, ServiceStatus.UNAVAILABLE)
        self.service_status[service_name] = status
        
        if old_status != status:
            logger.warning(f"Service '{service_name}' status changed: {old_status.value} -> {status.value}")
    
    def get_service_status(self, service_name: str) -> ServiceStatus:
        """
        Get current service status.
        
        Args:
            service_name: Name of the service
            
        Returns:
            ServiceStatus: Current status
        """
        return self.service_status.get(service_name, ServiceStatus.UNAVAILABLE)
    
    def register_fallback_handler(self, service_name: str, handler: Callable):
        """
        Register a fallback handler for a service.
        
        Args:
            service_name: Name of the service
            handler: Fallback handler function
        """
        self.fallback_handlers[service_name] = handler
        logger.info(f"Registered fallback handler for service: {service_name}")
    
    def should_use_fallback(self, service_name: str) -> bool:
        """
        Check if fallback should be used for a service.
        
        Args:
            service_name: Name of the service
            
        Returns:
            bool: True if fallback should be used
        """
        status = self.get_service_status(service_name)
        return status == ServiceStatus.UNAVAILABLE and self.config.enable_fallback
    
    def should_degrade_results(self, service_name: str) -> bool:
        """
        Check if results should be degraded for a service.
        
        Args:
            service_name: Name of the service
            
        Returns:
            bool: True if results should be degraded
        """
        status = self.get_service_status(service_name)
        return status == ServiceStatus.DEGRADED
    
    async def execute_with_fallback(
        self,
        service_name: str,
        primary_func: Callable,
        *args,
        **kwargs
    ) -> Any:
        """
        Execute function with fallback capability.
        
        Args:
            service_name: Name of the service
            primary_func: Primary function to execute
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Function result or fallback result
        """
        status = self.get_service_status(service_name)
        
        if status == ServiceStatus.UNAVAILABLE:
            if self.should_use_fallback(service_name):
                fallback_handler = self.fallback_handlers.get(service_name)
                if fallback_handler:
                    logger.warning(f"Using fallback for unavailable service: {service_name}")
                    try:
                        if asyncio.iscoroutinefunction(fallback_handler):
                            return await fallback_handler(*args, **kwargs)
                        else:
                            return fallback_handler(*args, **kwargs)
                    except Exception as e:
                        logger.error(f"Fallback handler failed for {service_name}: {e}")
                        raise
                else:
                    logger.error(f"No fallback handler registered for unavailable service: {service_name}")
                    raise RuntimeError(f"Service {service_name} is unavailable and no fallback is configured")
            else:
                raise RuntimeError(f"Service {service_name} is unavailable")
        
        # Execute primary function
        try:
            if asyncio.iscoroutinefunction(primary_func):
                result = await primary_func(*args, **kwargs)
            else:
                result = primary_func(*args, **kwargs)
            
            # Apply degradation if needed
            if self.should_degrade_results(service_name):
                result = self._apply_degradation(service_name, result)
            
            return result
            
        except Exception as e:
            logger.error(f"Primary function failed for {service_name}: {e}")
            self.update_service_status(service_name, ServiceStatus.UNAVAILABLE)
            
            # Try fallback
            if self.should_use_fallback(service_name):
                fallback_handler = self.fallback_handlers.get(service_name)
                if fallback_handler:
                    logger.warning(f"Primary function failed, using fallback for: {service_name}")
                    try:
                        if asyncio.iscoroutinefunction(fallback_handler):
                            return await fallback_handler(*args, **kwargs)
                        else:
                            return fallback_handler(*args, **kwargs)
                    except Exception as fallback_error:
                        logger.error(f"Fallback also failed for {service_name}: {fallback_error}")
                        raise e  # Raise original error
            
            raise
    
    def _apply_degradation(self, service_name: str, result: Any) -> Any:
        """
        Apply degradation to results.
        
        Args:
            service_name: Name of the service
            result: Original result
            
        Returns:
            Degraded result
        """
        logger.info(f"Applying degradation to results from service: {service_name}")
        
        # If result is a list, limit the number of items
        if isinstance(result, list):
            max_items = min(len(result), self.config.max_degraded_results)
            degraded_result = result[:max_items]
            logger.info(f"Degraded list result from {len(result)} to {len(degraded_result)} items")
            return degraded_result
        
        # If result is a dict with a list, limit the list
        if isinstance(result, dict):
            degraded_result = result.copy()
            for key, value in degraded_result.items():
                if isinstance(value, list):
                    max_items = min(len(value), self.config.max_degraded_results)
                    degraded_result[key] = value[:max_items]
                    logger.info(f"Degraded dict[{key}] from {len(value)} to {len(degraded_result[key])} items")
            return degraded_result
        
        # For other types, return as-is
        return result
    
    def get_system_health(self) -> Dict[str, Any]:
        """
        Get overall system health status.
        
        Returns:
            Dict with system health information
        """
        healthy_services = sum(1 for status in self.service_status.values() if status == ServiceStatus.HEALTHY)
        degraded_services = sum(1 for status in self.service_status.values() if status == ServiceStatus.DEGRADED)
        unavailable_services = sum(1 for status in self.service_status.values() if status == ServiceStatus.UNAVAILABLE)
        total_services = len(self.service_status)
        
        if unavailable_services > 0:
            overall_status = "degraded"
        elif degraded_services > 0:
            overall_status = "degraded"
        else:
            overall_status = "healthy"
        
        return {
            "overall_status": overall_status,
            "total_services": total_services,
            "healthy_services": healthy_services,
            "degraded_services": degraded_services,
            "unavailable_services": unavailable_services,
            "service_details": {
                name: status.value for name, status in self.service_status.items()
            },
            "fallback_enabled": self.config.enable_fallback,
            "registered_fallbacks": list(self.fallback_handlers.keys())
        }


# Global degradation manager
degradation_manager = GracefulDegradationManager()


# Fallback implementations for common services
def embedding_fallback(*args, **kwargs) -> List[Dict[str, Any]]:
    """
    Fallback for embedding service.
    
    Returns:
        List of mock embeddings
    """
    logger.warning("Using embedding service fallback - returning mock embeddings")
    
    # Return mock embeddings based on input
    chunks = kwargs.get('chunks', args[0] if args else [])
    if not isinstance(chunks, list):
        chunks = [chunks]
    
    mock_embeddings = []
    for i, chunk in enumerate(chunks):
        mock_embeddings.append({
            "chunk_id": getattr(chunk, 'id', f"fallback_chunk_{i}"),
            "embedding": [0.1] * 1536,  # Mock OpenAI embedding dimension
            "model": "fallback-model"
        })
    
    return mock_embeddings


async def retrieval_fallback(*args, **kwargs) -> List[Dict[str, Any]]:
    """
    Fallback for retrieval service.
    
    Returns:
        List of mock retrieved clauses
    """
    logger.warning("Using retrieval service fallback - returning mock clauses")
    
    query = kwargs.get('query', args[0] if args else "fallback query")
    top_k = kwargs.get('top_k', 5)
    
    mock_clauses = []
    for i in range(min(top_k, 3)):  # Limit fallback results
        mock_clauses.append({
            "chunk_id": f"fallback_clause_{i}",
            "content": f"This is a fallback clause for query: {query[:50]}...",
            "similarity_score": 0.5 - i * 0.1,
            "metadata": {
                "document_id": "fallback_document",
                "page_number": i + 1,
                "section": "Fallback Section"
            }
        })
    
    return mock_clauses


def llm_fallback(*args, **kwargs) -> str:
    """
    Fallback for LLM service.
    
    Returns:
        Fallback response message
    """
    logger.warning("Using LLM service fallback - returning generic response")
    
    query = kwargs.get('query', args[0] if args else "your question")
    
    return (
        f"I apologize, but I'm currently experiencing technical difficulties "
        f"and cannot provide a detailed response to your question about '{query[:100]}...'. "
        f"Please try again later or contact support for assistance."
    )


def query_processing_fallback(*args, **kwargs) -> Dict[str, Any]:
    """
    Fallback for query processing service.
    
    Returns:
        Basic query processing result
    """
    logger.warning("Using query processing fallback - returning basic processing")
    
    query = kwargs.get('query', args[0] if args else "fallback query")
    
    return {
        "processed_query": query,
        "intent": "general_inquiry",
        "entities": [],
        "confidence": 0.5,
        "processing_method": "fallback"
    }


# Register default fallback handlers
def register_default_fallbacks():
    """Register default fallback handlers for common services."""
    degradation_manager.register_fallback_handler("embedding_service", embedding_fallback)
    degradation_manager.register_fallback_handler("retrieval_engine", retrieval_fallback)
    degradation_manager.register_fallback_handler("llm_service", llm_fallback)
    degradation_manager.register_fallback_handler("query_service", query_processing_fallback)
    
    logger.info("Registered default fallback handlers")


# Decorator for graceful degradation
def with_graceful_degradation(service_name: str):
    """
    Decorator for adding graceful degradation to functions.
    
    Args:
        service_name: Name of the service
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        async def async_wrapper(*args, **kwargs):
            return await degradation_manager.execute_with_fallback(
                service_name, func, *args, **kwargs
            )
        
        def sync_wrapper(*args, **kwargs):
            # For sync functions, we need to handle the async execution
            return asyncio.run(
                degradation_manager.execute_with_fallback(
                    service_name, func, *args, **kwargs
                )
            )
        
        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator


# Initialize default configuration
register_default_fallbacks()

# Register common services
degradation_manager.register_service("embedding_service", ServiceStatus.HEALTHY)
degradation_manager.register_service("retrieval_engine", ServiceStatus.HEALTHY)
degradation_manager.register_service("llm_service", ServiceStatus.HEALTHY)
degradation_manager.register_service("query_service", ServiceStatus.HEALTHY)
degradation_manager.register_service("ingestion_service", ServiceStatus.HEALTHY)
degradation_manager.register_service("chunking_service", ServiceStatus.HEALTHY)
degradation_manager.register_service("matching_service", ServiceStatus.HEALTHY)