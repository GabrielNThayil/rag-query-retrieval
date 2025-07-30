"""
Rate limiting middleware for API endpoints.
"""
import time
import logging
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict, deque
import asyncio

from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse
import redis.asyncio as redis

from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class RateLimitConfig:
    """Configuration for rate limiting."""
    requests_per_minute: int = 100
    burst_size: int = 20
    window_size: int = 60  # seconds
    block_duration: int = 300  # seconds to block after limit exceeded


class InMemoryRateLimiter:
    """In-memory rate limiter using sliding window."""
    
    def __init__(self, config: RateLimitConfig):
        """Initialize in-memory rate limiter."""
        self.config = config
        self.requests: Dict[str, deque] = defaultdict(deque)
        self.blocked_until: Dict[str, float] = {}
        self._lock = asyncio.Lock()
    
    async def is_allowed(self, identifier: str) -> Tuple[bool, Dict[str, int]]:
        """
        Check if request is allowed for identifier.
        
        Args:
            identifier: Client identifier (IP, user ID, etc.)
            
        Returns:
            Tuple[bool, Dict[str, int]]: (allowed, rate_limit_info)
        """
        async with self._lock:
            current_time = time.time()
            
            # Check if currently blocked
            if identifier in self.blocked_until:
                if current_time < self.blocked_until[identifier]:
                    remaining_block = int(self.blocked_until[identifier] - current_time)
                    return False, {
                        "requests_remaining": 0,
                        "reset_time": int(self.blocked_until[identifier]),
                        "blocked_for": remaining_block
                    }
                else:
                    # Block period expired
                    del self.blocked_until[identifier]
            
            # Clean old requests outside window
            request_times = self.requests[identifier]
            window_start = current_time - self.config.window_size
            
            while request_times and request_times[0] < window_start:
                request_times.popleft()
            
            # Check rate limit
            current_requests = len(request_times)
            
            if current_requests >= self.config.requests_per_minute:
                # Rate limit exceeded, block the identifier
                self.blocked_until[identifier] = current_time + self.config.block_duration
                logger.warning(f"Rate limit exceeded for {identifier}, blocked for {self.config.block_duration}s")
                
                return False, {
                    "requests_remaining": 0,
                    "reset_time": int(current_time + self.config.block_duration),
                    "blocked_for": self.config.block_duration
                }
            
            # Check burst limit
            recent_window = current_time - 10  # Last 10 seconds for burst
            recent_requests = sum(1 for req_time in request_times if req_time > recent_window)
            
            if recent_requests >= self.config.burst_size:
                logger.warning(f"Burst limit exceeded for {identifier}")
                return False, {
                    "requests_remaining": 0,
                    "reset_time": int(current_time + 10),
                    "burst_exceeded": True
                }
            
            # Allow request
            request_times.append(current_time)
            
            return True, {
                "requests_remaining": self.config.requests_per_minute - current_requests - 1,
                "reset_time": int(window_start + self.config.window_size),
                "current_requests": current_requests + 1
            }
    
    async def get_stats(self) -> Dict[str, int]:
        """Get rate limiter statistics."""
        async with self._lock:
            current_time = time.time()
            
            active_clients = len(self.requests)
            blocked_clients = sum(
                1 for block_time in self.blocked_until.values()
                if block_time > current_time
            )
            
            total_requests = sum(len(req_times) for req_times in self.requests.values())
            
            return {
                "active_clients": active_clients,
                "blocked_clients": blocked_clients,
                "total_requests_tracked": total_requests,
                "config_requests_per_minute": self.config.requests_per_minute,
                "config_burst_size": self.config.burst_size
            }


class RedisRateLimiter:
    """Redis-based distributed rate limiter."""
    
    def __init__(self, config: RateLimitConfig, redis_client: redis.Redis):
        """Initialize Redis rate limiter."""
        self.config = config
        self.redis = redis_client
    
    async def is_allowed(self, identifier: str) -> Tuple[bool, Dict[str, int]]:
        """
        Check if request is allowed using Redis sliding window.
        
        Args:
            identifier: Client identifier
            
        Returns:
            Tuple[bool, Dict[str, int]]: (allowed, rate_limit_info)
        """
        try:
            current_time = time.time()
            window_start = current_time - self.config.window_size
            
            # Redis key for this identifier
            key = f"rate_limit:{identifier}"
            block_key = f"rate_limit_block:{identifier}"
            
            # Check if blocked
            blocked_until = await self.redis.get(block_key)
            if blocked_until:
                blocked_until = float(blocked_until)
                if current_time < blocked_until:
                    remaining_block = int(blocked_until - current_time)
                    return False, {
                        "requests_remaining": 0,
                        "reset_time": int(blocked_until),
                        "blocked_for": remaining_block
                    }
                else:
                    # Block expired, remove it
                    await self.redis.delete(block_key)
            
            # Use Redis pipeline for atomic operations
            pipe = self.redis.pipeline()
            
            # Remove old entries
            pipe.zremrangebyscore(key, 0, window_start)
            
            # Count current requests
            pipe.zcard(key)
            
            # Execute pipeline
            results = await pipe.execute()
            current_requests = results[1]
            
            if current_requests >= self.config.requests_per_minute:
                # Rate limit exceeded, block the identifier
                block_until = current_time + self.config.block_duration
                await self.redis.setex(block_key, self.config.block_duration, block_until)
                
                logger.warning(f"Rate limit exceeded for {identifier}, blocked for {self.config.block_duration}s")
                
                return False, {
                    "requests_remaining": 0,
                    "reset_time": int(block_until),
                    "blocked_for": self.config.block_duration
                }
            
            # Check burst limit (last 10 seconds)
            burst_window_start = current_time - 10
            recent_requests = await self.redis.zcount(key, burst_window_start, current_time)
            
            if recent_requests >= self.config.burst_size:
                logger.warning(f"Burst limit exceeded for {identifier}")
                return False, {
                    "requests_remaining": 0,
                    "reset_time": int(current_time + 10),
                    "burst_exceeded": True
                }
            
            # Allow request - add to sliding window
            pipe = self.redis.pipeline()
            pipe.zadd(key, {str(current_time): current_time})
            pipe.expire(key, self.config.window_size + 10)  # Extra buffer for cleanup
            await pipe.execute()
            
            return True, {
                "requests_remaining": self.config.requests_per_minute - current_requests - 1,
                "reset_time": int(window_start + self.config.window_size),
                "current_requests": current_requests + 1
            }
            
        except Exception as e:
            logger.error(f"Redis rate limiter error: {e}")
            # Fallback to allowing request if Redis fails
            return True, {"error": "rate_limiter_unavailable"}


class RateLimitMiddleware:
    """Rate limiting middleware for FastAPI."""
    
    def __init__(self):
        """Initialize rate limit middleware."""
        self.settings = get_settings()
        
        # Configuration
        self.config = RateLimitConfig(
            requests_per_minute=getattr(self.settings.api, 'rate_limit_requests_per_minute', 100),
            burst_size=getattr(self.settings.api, 'rate_limit_burst_size', 20),
            window_size=60,
            block_duration=300
        )
        
        # Initialize rate limiter
        self.limiter = InMemoryRateLimiter(self.config)
        self._redis_limiter: Optional[RedisRateLimiter] = None
        
        # Exempt paths
        self.exempt_paths = {
            "/health",
            "/docs",
            "/redoc",
            "/openapi.json",
            "/monitoring/health",
            "/monitoring/metrics"
        }
        
        logger.info(f"Rate limiting initialized: {self.config.requests_per_minute} req/min, burst: {self.config.burst_size}")
    
    async def initialize_redis_limiter(self, redis_client: redis.Redis):
        """Initialize Redis-based rate limiter."""
        self._redis_limiter = RedisRateLimiter(self.config, redis_client)
        logger.info("Redis rate limiter initialized")
    
    def _get_client_identifier(self, request: Request) -> str:
        """
        Get client identifier for rate limiting.
        
        Args:
            request: FastAPI request
            
        Returns:
            str: Client identifier
        """
        # Try to get user ID from authentication
        if hasattr(request.state, 'user') and request.state.user:
            return f"user:{request.state.user.user_id}"
        
        # Fall back to IP address
        client_ip = request.client.host if request.client else "unknown"
        
        # Check for forwarded IP headers
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            client_ip = forwarded_for.split(",")[0].strip()
        
        real_ip = request.headers.get("X-Real-IP")
        if real_ip:
            client_ip = real_ip.strip()
        
        return f"ip:{client_ip}"
    
    async def __call__(self, request: Request, call_next):
        """Process request with rate limiting."""
        # Skip rate limiting for exempt paths
        if request.url.path in self.exempt_paths:
            return await call_next(request)
        
        # Get client identifier
        client_id = self._get_client_identifier(request)
        
        # Check rate limit
        limiter = self._redis_limiter if self._redis_limiter else self.limiter
        
        try:
            allowed, rate_info = await limiter.is_allowed(client_id)
            
            if not allowed:
                # Rate limit exceeded
                logger.warning(
                    f"Rate limit exceeded for {client_id} on {request.url.path}",
                    extra={"client_id": client_id, "path": request.url.path, "rate_info": rate_info}
                )
                
                # Determine error message
                if rate_info.get("burst_exceeded"):
                    message = "Too many requests in a short time. Please slow down."
                    retry_after = 10
                elif rate_info.get("blocked_for"):
                    message = f"Rate limit exceeded. Try again in {rate_info['blocked_for']} seconds."
                    retry_after = rate_info["blocked_for"]
                else:
                    message = "Rate limit exceeded. Please try again later."
                    retry_after = 60
                
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={
                        "error": {
                            "type": "rate_limit_exceeded",
                            "message": message,
                            "retry_after": retry_after,
                            "rate_limit_info": rate_info
                        }
                    },
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(self.config.requests_per_minute),
                        "X-RateLimit-Remaining": str(rate_info.get("requests_remaining", 0)),
                        "X-RateLimit-Reset": str(rate_info.get("reset_time", 0))
                    }
                )
            
            # Process request
            response = await call_next(request)
            
            # Add rate limit headers to response
            response.headers["X-RateLimit-Limit"] = str(self.config.requests_per_minute)
            response.headers["X-RateLimit-Remaining"] = str(rate_info.get("requests_remaining", 0))
            response.headers["X-RateLimit-Reset"] = str(rate_info.get("reset_time", 0))
            
            return response
            
        except Exception as e:
            logger.error(f"Rate limiting error: {e}")
            # Continue processing if rate limiter fails
            return await call_next(request)
    
    async def get_stats(self) -> Dict[str, int]:
        """Get rate limiting statistics."""
        limiter = self._redis_limiter if self._redis_limiter else self.limiter
        return await limiter.get_stats()


# Global rate limit middleware instance
rate_limit_middleware = RateLimitMiddleware()


def get_rate_limit_middleware() -> RateLimitMiddleware:
    """Get the rate limit middleware instance."""
    return rate_limit_middleware