"""Application settings via pydantic-settings."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Configuration for the segmentation service."""

    ollama_url: str = "http://ollama:11434"
    vlm_model: str = "qwen3-vl:8b"
    vlm_timeout_seconds: float = 600.0
    vlm_max_tokens_segmentation: int = 4096
    vlm_max_tokens_text_extraction: int = 2048
    render_dpi: int = 300
    max_upload_size_mb: int = 50
    debug_mode: bool = False
    debug_output_dir: str = "output"

    model_config = {"env_prefix": "", "case_sensitive": False}


settings = Settings()
