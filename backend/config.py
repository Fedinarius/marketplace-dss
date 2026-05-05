from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DATABASE_URL:     str = ""
    WILDBOX_BASE_URL: str = "https://wildbox.ru/api/wb_dynamic/warehouses/"
    DEFAULT_FETCH_DAYS: int = 30

    # ── Wildbox auth ──
    WILDBOX_AUTH_TOKEN: str = ""   
    WILDBOX_COMPANY_ID: str = ""
    WILDBOX_USER_ID:    str = ""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()