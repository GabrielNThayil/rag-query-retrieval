"""
Configuration management for the RAG system.
"""
import os
from typing import Optional, List, Dict, Any
from pydantic import Field, validator
from pydantic_settings import BaseSettings
from functools import lru_cache


class OpenAIConfig(BaseSettings):
    """OpenAI API configuration."""
    api_key: str = Field(..., env="OPENAI_API_KEY")
    embedding_model: str = Field("text-embedding-3-large", env="OPENAI_EMBEDDING_MODEL")
    chat_model: str = Field("gpt-4", env="OPENAI_CHAT_MODEL")
    max_retries: int = Field(3, env="OPENAI_MAX_RETRIES")
    timeout_seconds: int = Field(30, env="OPENAI_TIMEOUT")
    temperature: float = Field(0.1, env="OPENAI_TEMPERATURE")
    
    @validator("temperature")
    def validate_temperature(cls, v):
        if not 0.0 <= v <= 2.0:
            raise ValueError("Temperature must be between 0.0 and 2.0")
        return v


class PineconeConfig(BaseSettings):
    """Pinecone vector database configuration."""
    api_key: str = Field(..., env="PINECONE_API_KEY")
    environment: str = Field(..., env="PINECONE_ENVIRONMENT")
    index_name: str = Field("rag-system", env="PINECONE_INDEX_NAME")
    dimension: int = Field(3072, env="PINECONE_DIMENSION")
    metric: str = Field("cosine", env="PINECONE_METRIC")
    namespace: str = Field("default", env="PINECONE_NAMESPACE")


class FAISSConfig(BaseSettings):
    """FAISS local vector database configuration."""
    index_path: str = Field("./data/faiss_index", env="FAISS_INDEX_PATH")
    dimension: int = Field(3072, env="FAISS_DIMENSION")
    index_type: str = Field("IndexFlatIP", env="FAISS_INDEX_TYPE")
    use_gpu: bool = Field(False, env="FAISS_USE_GPU")


class DatabaseConfig(BaseSettings):
    """PostgreSQL database configuration."""
    host: str = Field("localhost", env="DB_HOST")
    port: int = Field(5432, env="DB_PORT")
    database: str = Field("rag_system", env="DB_NAME")
    username: str = Field("postgres", env="DB_USER")
    password: str = Field(..., env="DB_PASSWORD")
    pool_size: int = Field(10, env="DB_POOL_SIZE")
    max_overflow: int = Field(20, env="DB_MAX_OVERFLOW")
    
    @property
    def url(self) -> str:
        """Get database URL."""
        return f"postgresql://{self.username}:{self.password}@{self.host}:{self.port}/{self.database}"


class ChunkingConfig(BaseSettings):
    """Text chunking configuration."""
    max_chunk_size: int = Field(512, env="CHUNK_MAX_SIZE")
    overlap_size: int = Field(50, env="CHUNK_OVERLAP_SIZE")
    min_chunk_size: int = Field(50, env="CHUNK_MIN_SIZE")
    sentence_splitter: str = Field("spacy", env="CHUNK_SENTENCE_SPLITTER")
    preserve_hierarchy: bool = Field(True, env="CHUNK_PRESERVE_HIERARCHY")
    
    @validator("max_chunk_size")
    def validate_max_chunk_size(cls, v):
        if v <= 0:
            raise ValueError("Max chunk size must be positive")
        return v
    
    @validator("overlap_size")
    def validate_overlap_size(cls, v, values):
        if v < 0:
            raise ValueError("Overlap size cannot be negative")
        if "max_chunk_size" in values and v >= values["max_chunk_size"]:
            raise ValueError("Overlap size must be less than max chunk size")
        return v


class RetrievalConfig(BaseSettings):
    """Retrieval system configuration."""
    top_k: int = Field(10, env="RETRIEVAL_TOP_K")
    similarity_threshold: float = Field(0.7, env="RETRIEVAL_SIMILARITY_THRESHOLD")
    use_hybrid_search: bool = Field(True, env="RETRIEVAL_USE_HYBRID")
    bm25_weight: float = Field(0.3, env="RETRIEVAL_BM25_WEIGHT")
    dense_weight: float = Field(0.7, env="RETRIEVAL_DENSE_WEIGHT")
    rerank_top_k: int = Field(5, env="RETRIEVAL_RERANK_TOP_K")
    
    @validator("similarity_threshold")
    def validate_similarity_threshold(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError("Similarity threshold must be between 0.0 and 1.0")
        return v
    
    @validator("bm25_weight", "dense_weight")
    def validate_weights(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError("Weights must be between 0.0 and 1.0")
        return v


class MatchingConfig(BaseSettings):
    """Clause matching configuration."""
    cross_encoder_model: str = Field("cross-encoder/ms-marco-MiniLM-L-6-v2", env="MATCHING_CROSS_ENCODER_MODEL")
    confidence_threshold: float = Field(0.6, env="MATCHING_CONFIDENCE_THRESHOLD")
    max_rerank_results: int = Field(20, env="MATCHING_MAX_RERANK_RESULTS")
    diversity_threshold: float = Field(0.8, env="MATCHING_DIVERSITY_THRESHOLD")
    max_diverse_results: int = Field(10, env="MATCHING_MAX_DIVERSE_RESULTS")
    
    @validator("confidence_threshold", "diversity_threshold")
    def validate_thresholds(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError("Threshold must be between 0.0 and 1.0")
        return v


class ProcessingConfig(BaseSettings):
    """Document processing configuration."""
    batch_size: int = Field(16, env="PROCESSING_BATCH_SIZE")
    max_workers: int = Field(4, env="PROCESSING_MAX_WORKERS")
    timeout_seconds: int = Field(300, env="PROCESSING_TIMEOUT")
    temp_dir: str = Field("/tmp/rag_processing", env="PROCESSING_TEMP_DIR")
    max_file_size_mb: int = Field(100, env="PROCESSING_MAX_FILE_SIZE_MB")
    
    @validator("batch_size", "max_workers")
    def validate_positive_integers(cls, v):
        if v <= 0:
            raise ValueError("Value must be positive")
        return v


class LoggingConfig(BaseSettings):
    """Logging configuration."""
    level: str = Field("INFO", env="LOG_LEVEL")
    format: str = Field(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        env="LOG_FORMAT"
    )
    file_path: Optional[str] = Field(None, env="LOG_FILE_PATH")
    max_file_size_mb: int = Field(10, env="LOG_MAX_FILE_SIZE_MB")
    backup_count: int = Field(5, env="LOG_BACKUP_COUNT")
    enable_json_logging: bool = Field(False, env="LOG_ENABLE_JSON")
    
    @validator("level")
    def validate_log_level(cls, v):
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"Log level must be one of {valid_levels}")
        return v.upper()


class APIConfig(BaseSettings):
    """API server configuration."""
    host: str = Field("0.0.0.0", env="API_HOST")
    port: int = Field(8000, env="API_PORT")
    workers: int = Field(1, env="API_WORKERS")
    reload: bool = Field(False, env="API_RELOAD")
    debug: bool = Field(False, env="API_DEBUG")
    cors_origins: List[str] = Field(["*"], env="API_CORS_ORIGINS")
    rate_limit_per_minute: int = Field(60, env="API_RATE_LIMIT_PER_MINUTE")
    
    @validator("port")
    def validate_port(cls, v):
        if not 1 <= v <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        return v


class AuthConfig(BaseSettings):
    """Authentication configuration."""
    secret_key: str = Field(..., env="AUTH_SECRET_KEY")
    algorithm: str = Field("HS256", env="AUTH_ALGORITHM")
    token_expire_minutes: int = Field(30, env="AUTH_TOKEN_EXPIRE_MINUTES")
    require_auth: bool = Field(True, env="AUTH_REQUIRE_AUTH")


class MonitoringConfig(BaseSettings):
    """Monitoring and observability configuration."""
    enable_metrics: bool = Field(True, env="MONITORING_ENABLE_METRICS")
    enable_tracing: bool = Field(True, env="MONITORING_ENABLE_TRACING")
    metrics_port: int = Field(9090, env="MONITORING_METRICS_PORT")
    jaeger_endpoint: Optional[str] = Field(None, env="MONITORING_JAEGER_ENDPOINT")
    service_name: str = Field("rag-system", env="MONITORING_SERVICE_NAME")


class Settings(BaseSettings):
    """Main application settings."""
    environment: str = Field("development", env="ENVIRONMENT")
    debug: bool = Field(False, env="DEBUG")
    
    # Component configurations
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    pinecone: PineconeConfig = Field(default_factory=PineconeConfig)
    faiss: FAISSConfig = Field(default_factory=FAISSConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    matching: MatchingConfig = Field(default_factory=MatchingConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    
    # Vector store selection
    use_pinecone: bool = Field(True, env="USE_PINECONE")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    
    @validator("environment")
    def validate_environment(cls, v):
        valid_envs = ["development", "staging", "production"]
        if v.lower() not in valid_envs:
            raise ValueError(f"Environment must be one of {valid_envs}")
        return v.lower()


@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()


def create_directories():
    """Create necessary directories for the application."""
    settings = get_settings()
    
    directories = [
        settings.processing.temp_dir,
        settings.faiss.index_path,
        os.path.dirname(settings.logging.file_path) if settings.logging.file_path else None,
    ]
    
    for directory in directories:
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)


# Environment-specific configurations
def is_development() -> bool:
    """Check if running in development environment."""
    return get_settings().environment == "development"


def is_production() -> bool:
    """Check if running in production environment."""
    return get_settings().environment == "production"


def is_testing() -> bool:
    """Check if running in test environment."""
    return get_settings().environment == "testing"