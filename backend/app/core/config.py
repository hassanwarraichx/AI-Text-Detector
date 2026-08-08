from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    MODEL_CACHE_DIR: str = "./model_cache"
    # Phase 4b: the React dev server (Vite, default port 5173) is a different
    # origin from the API, so the API must allow its cross-origin requests.
    # Env override example: CORS_ORIGINS=["https://app.example.com"]
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


settings = Settings()
