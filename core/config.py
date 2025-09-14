# core/config.py
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    GOOGLE_API_KEY: str
    PERPLEXITY_API_KEY: str
    OPENROUTER_API_KEY: str

    class Config:
        env_file = ".env"

settings = Settings()