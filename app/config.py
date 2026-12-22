"""Process settings from environment. Model settings come from the admin panel (see runtime_config)."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    backend_url: str = "http://localhost:5000"
    internal_api_key: str
    database_url: str
    frontend_url: str = "http://localhost:3000"
    port: int = 8000
    config_ttl_seconds: int = 30

    @property
    def sqlalchemy_url(self) -> str:
        url = self.database_url.replace("postgres://", "postgresql://", 1)
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        # psycopg does not accept channel_binding in the URL query
        return url.replace("&channel_binding=require", "").replace("channel_binding=require&", "")


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
