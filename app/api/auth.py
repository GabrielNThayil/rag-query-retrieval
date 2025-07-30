"""
Authentication middleware and token validation for the RAG system API.
"""
import logging
import time
import hashlib
import secrets
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

from fastapi import HTTPException, status, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
import bcrypt

from app.config import get_settings

logger = logging.getLogger(__name__)

# The specific token for the hackathon
HACKATHON_TOKEN = "b74225f9603fbdd03691c8ec6ee4f56bcec4f241d8fd1b98a57f3ed069240067"

security = HTTPBearer()


@dataclass
class User:
    """User model for authentication."""
    user_id: str
    username: str
    email: Optional[str] = None
    permissions: List[str] = None
    is_active: bool = True
    created_at: Optional[datetime] = None
    last_login: Optional[datetime] = None


@dataclass
class TokenData:
    """Token data model."""
    user_id: str
    username: str
    permissions: List[str]
    exp: datetime
    iat: datetime
    token_type: str = "access"


class AuthenticationError(Exception):
    """Custom authentication error."""
    def __init__(self, message: str, status_code: int = 401):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class TokenManager:
    """Token management for authentication."""
    
    def __init__(self):
        """Initialize token manager."""
        try:
            self.settings = get_settings()
            self.secret_key = self.settings.auth.secret_key
            self.algorithm = self.settings.auth.algorithm
            self.token_expire_minutes = self.settings.auth.token_expire_minutes
        except Exception:
            # Fallback for testing
            self.secret_key = "test-secret-key-for-development-only"
            self.algorithm = "HS256"
            self.token_expire_minutes = 30
        
        logger.info("Initialized token manager")
    
    def create_access_token(self, user: User, expires_delta: Optional[timedelta] = None) -> str:
        """
        Create JWT access token for user.
        
        Args:
            user: User object
            expires_delta: Optional custom expiration time
            
        Returns:
            str: JWT token
        """
        try:
            if expires_delta:
                expire = datetime.utcnow() + expires_delta
            else:
                expire = datetime.utcnow() + timedelta(minutes=self.token_expire_minutes)
            
            to_encode = {
                "sub": user.user_id,
                "username": user.username,
                "permissions": user.permissions or [],
                "exp": expire,
                "iat": datetime.utcnow(),
                "type": "access"
            }
            
            encoded_jwt = jwt.encode(to_encode, self.secret_key, algorithm=self.algorithm)
            
            logger.info(f"Created access token for user: {user.username}")
            return encoded_jwt
            
        except Exception as e:
            logger.error(f"Error creating access token: {e}")
            raise AuthenticationError("Failed to create access token")
    
    def verify_token(self, token: str) -> TokenData:
        """
        Verify and decode JWT token.
        
        Args:
            token: JWT token string
            
        Returns:
            TokenData: Decoded token data
            
        Raises:
            AuthenticationError: If token is invalid
        """
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            
            user_id: str = payload.get("sub")
            username: str = payload.get("username")
            permissions: List[str] = payload.get("permissions", [])
            exp: datetime = datetime.fromtimestamp(payload.get("exp"))
            iat: datetime = datetime.fromtimestamp(payload.get("iat"))
            token_type: str = payload.get("type", "access")
            
            if user_id is None or username is None:
                raise AuthenticationError("Invalid token payload")
            
            # Check if token is expired
            if datetime.utcnow() > exp:
                raise AuthenticationError("Token has expired", 401)
            
            return TokenData(
                user_id=user_id,
                username=username,
                permissions=permissions,
                exp=exp,
                iat=iat,
                token_type=token_type
            )
            
        except JWTError as e:
            logger.warning(f"JWT decode error: {e}")
            raise AuthenticationError("Invalid token format")
        except Exception as e:
            logger.error(f"Token verification error: {e}")
            raise AuthenticationError("Token verification failed")
    
    def refresh_token(self, token: str) -> str:
        """
        Refresh an access token.
        
        Args:
            token: Current JWT token
            
        Returns:
            str: New JWT token
        """
        try:
            token_data = self.verify_token(token)
            
            # Create new user object from token data
            user = User(
                user_id=token_data.user_id,
                username=token_data.username,
                permissions=token_data.permissions
            )
            
            # Create new token
            return self.create_access_token(user)
            
        except Exception as e:
            logger.error(f"Token refresh error: {e}")
            raise AuthenticationError("Failed to refresh token")


class AuthenticationService:
    """Authentication service for user management."""
    
    def __init__(self):
        """Initialize authentication service."""
        self.token_manager = TokenManager()
        self.active_sessions: Dict[str, Dict[str, Any]] = {}
        
        logger.info("Initialized authentication service")
    
    def authenticate_hackathon_token(self, token: str) -> User:
        """
        Authenticate hackathon-specific token.
        
        Args:
            token: Token to authenticate
            
        Returns:
            User: Authenticated user
            
        Raises:
            AuthenticationError: If authentication fails
        """
        if token != HACKATHON_TOKEN:
            raise AuthenticationError("Invalid hackathon token")
        
        # Return hackathon user
        return User(
            user_id="hackathon_user",
            username="hackathon_team",
            email="team@hackathon.com",
            permissions=["read", "write", "admin"],
            is_active=True,
            created_at=datetime.utcnow(),
            last_login=datetime.utcnow()
        )
    
    def authenticate_jwt_token(self, token: str) -> User:
        """
        Authenticate JWT token.
        
        Args:
            token: JWT token to authenticate
            
        Returns:
            User: Authenticated user
            
        Raises:
            AuthenticationError: If authentication fails
        """
        token_data = self.token_manager.verify_token(token)
        
        return User(
            user_id=token_data.user_id,
            username=token_data.username,
            permissions=token_data.permissions,
            is_active=True,
            last_login=datetime.utcnow()
        )
    
    def create_session(self, user: User, request: Request) -> str:
        """
        Create user session.
        
        Args:
            user: Authenticated user
            request: FastAPI request object
            
        Returns:
            str: Session ID
        """
        session_id = secrets.token_urlsafe(32)
        
        self.active_sessions[session_id] = {
            "user": user,
            "created_at": datetime.utcnow(),
            "last_activity": datetime.utcnow(),
            "ip_address": request.client.host if request.client else "unknown",
            "user_agent": request.headers.get("user-agent", "unknown")
        }
        
        logger.info(f"Created session for user: {user.username}")
        return session_id
    
    def validate_session(self, session_id: str) -> Optional[User]:
        """
        Validate user session.
        
        Args:
            session_id: Session ID to validate
            
        Returns:
            Optional[User]: User if session is valid, None otherwise
        """
        session = self.active_sessions.get(session_id)
        if not session:
            return None
        
        # Check session timeout (24 hours)
        if datetime.utcnow() - session["last_activity"] > timedelta(hours=24):
            del self.active_sessions[session_id]
            return None
        
        # Update last activity
        session["last_activity"] = datetime.utcnow()
        
        return session["user"]
    
    def revoke_session(self, session_id: str) -> bool:
        """
        Revoke user session.
        
        Args:
            session_id: Session ID to revoke
            
        Returns:
            bool: True if session was revoked, False if not found
        """
        if session_id in self.active_sessions:
            user = self.active_sessions[session_id]["user"]
            del self.active_sessions[session_id]
            logger.info(f"Revoked session for user: {user.username}")
            return True
        return False
    
    def get_active_sessions_count(self) -> int:
        """Get count of active sessions."""
        return len(self.active_sessions)
    
    def cleanup_expired_sessions(self) -> int:
        """
        Clean up expired sessions.
        
        Returns:
            int: Number of sessions cleaned up
        """
        expired_sessions = []
        cutoff_time = datetime.utcnow() - timedelta(hours=24)
        
        for session_id, session_data in self.active_sessions.items():
            if session_data["last_activity"] < cutoff_time:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del self.active_sessions[session_id]
        
        if expired_sessions:
            logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")
        
        return len(expired_sessions)


# Global authentication service instance
auth_service = AuthenticationService()


async def verify_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    request: Request = None
) -> User:
    """
    Verify the bearer token from the Authorization header.
    
    Args:
        credentials: HTTP authorization credentials
        request: FastAPI request object
        
    Returns:
        User: Authenticated user
        
    Raises:
        HTTPException: If token is invalid or missing
    """
    try:
        # Extract token from credentials
        token = credentials.credentials
        
        # Try hackathon token first
        try:
            user = auth_service.authenticate_hackathon_token(token)
            logger.info(f"Authenticated hackathon user: {user.username}")
            return user
        except AuthenticationError:
            pass
        
        # Try JWT token
        try:
            user = auth_service.authenticate_jwt_token(token)
            logger.info(f"Authenticated JWT user: {user.username}")
            return user
        except AuthenticationError as e:
            logger.warning(f"JWT authentication failed: {e.message}")
        
        # If both fail, raise HTTP exception
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Authentication error: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def optional_verify_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    request: Request = None
) -> Optional[User]:
    """
    Optionally verify token - for endpoints that can work with or without auth.
    
    Args:
        credentials: Optional HTTP authorization credentials
        request: FastAPI request object
        
    Returns:
        Optional[User]: Authenticated user if token provided, None otherwise
    """
    if not credentials:
        return None
    
    try:
        return await verify_token(credentials, request)
    except HTTPException:
        return None


def get_current_user(user: User = Depends(verify_token)) -> User:
    """
    Get current authenticated user.
    
    Args:
        user: Authenticated user from token verification
        
    Returns:
        User: Current user
    """
    return user


def require_permission(required_permission: str):
    """
    Dependency factory for requiring specific permissions.
    
    Args:
        required_permission: Permission required to access endpoint
        
    Returns:
        Dependency function
    """
    def permission_checker(user: User = Depends(get_current_user)) -> User:
        if required_permission not in (user.permissions or []):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission '{required_permission}' required"
            )
        return user
    
    return permission_checker


def require_admin(user: User = Depends(get_current_user)) -> User:
    """
    Require admin permission.
    
    Args:
        user: Current user
        
    Returns:
        User: Admin user
        
    Raises:
        HTTPException: If user is not admin
    """
    if "admin" not in (user.permissions or []):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin permission required"
        )
    return user


async def create_access_token_endpoint(username: str, password: str) -> Dict[str, Any]:
    """
    Create access token for user (for future use).
    
    Args:
        username: Username
        password: Password
        
    Returns:
        Dict containing access token and user info
        
    Raises:
        HTTPException: If authentication fails
    """
    # This is a placeholder for future implementation
    # For now, only hackathon token is supported
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Username/password authentication not implemented. Use hackathon token."
    )


def get_auth_stats() -> Dict[str, Any]:
    """
    Get authentication statistics.
    
    Returns:
        Dict with authentication statistics
    """
    return {
        "active_sessions": auth_service.get_active_sessions_count(),
        "authentication_methods": ["hackathon_token", "jwt_token"],
        "token_manager_initialized": auth_service.token_manager is not None
    }


async def cleanup_auth_sessions() -> Dict[str, int]:
    """
    Clean up expired authentication sessions.
    
    Returns:
        Dict with cleanup statistics
    """
    expired_count = auth_service.cleanup_expired_sessions()
    return {
        "expired_sessions_cleaned": expired_count,
        "active_sessions_remaining": auth_service.get_active_sessions_count()
    }