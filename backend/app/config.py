from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()  # export LANGSMITH_* etc. to os.environ for libs that read env directly


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    model_main: str = "llama-3.3-70b-versatile"
    model_small: str = "llama-3.1-8b-instant"

    github_token: str = ""
    allowed_repos: str = "Veds22/patchpilot-demo-bugs"
    allowed_origins: str = "http://localhost:5173"

    max_steps: int = 8
    pytest_timeout_s: int = 30
    run_token_budget: int = 40_000
    daily_run_cap: int = 50
    max_patch_bytes: int = 4_000

    workdir: Path = Path("workdir")
    checkpoint_db: Path = Path("workdir/checkpoints.sqlite")
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765

    @property
    def allowed_repos_list(self) -> list[str]:
        return [r.strip() for r in self.allowed_repos.split(",") if r.strip()]

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def mcp_url(self) -> str:
        return f"http://{self.mcp_host}:{self.mcp_port}/mcp"


settings = Settings()