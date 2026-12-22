"""Configuration, read from the environment.

Two rules, both deliberate:

1. A missing or placeholder API key is a hard failure, not a warning. A pipeline
   that runs with a placeholder produces an empty store and a forecast of
   nothing, and the failure surfaces days later as "why are there no numbers".
2. The resource id is configuration, not a constant. data.gov.in has
   re-published the Agmarknet dataset under new resource ids before; pinning it
   in code means a dataset migration becomes a code change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

#: Fragments that mark a value as still being the shipped example.
PLACEHOLDER_FRAGMENTS = ("change-me", "changeme", "you@example.com", "your-email", "<your")

#: No published ceiling for api.data.gov.in. This is a politeness limit we pick.
DEFAULT_RPS = 5.0
MAX_RPS = 10.0

DEFAULT_RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"
API_BASE = "https://api.data.gov.in/resource"


class ConfigError(RuntimeError):
    """Configuration is missing or still carries a placeholder."""


def _looks_like_placeholder(value: str) -> bool:
    low = value.strip().lower()
    return any(fragment in low for fragment in PLACEHOLDER_FRAGMENTS)


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from a .env file into os.environ.

    Never overwrites a variable that is already set, so an explicit environment
    always wins over the file. Written by hand rather than pulling in
    python-dotenv for a 20-line job.
    """
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    """Everything the ingest side needs, validated at construction."""

    api_key: str
    resource_id: str
    user_agent: str
    rps: float
    data_dir: Path

    @property
    def resource_url(self) -> str:
        return f"{API_BASE}/{self.resource_id}"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def panel_dir(self) -> Path:
        return self.data_dir / "panel"


def load_settings(env: dict[str, str] | None = None, *, data_dir: str | Path = "data") -> Settings:
    """Build Settings from the environment, refusing placeholders.

    Raises ConfigError with an actionable message rather than returning a
    half-valid object.
    """
    source = os.environ if env is None else env

    key = (source.get("DATAGOV_API_KEY") or "").strip()
    if not key:
        raise ConfigError(
            "DATAGOV_API_KEY is not set. Register a free key at https://data.gov.in, "
            "then copy .env.example to .env and paste it in."
        )
    if _looks_like_placeholder(key):
        raise ConfigError(
            f"DATAGOV_API_KEY is still the example value ({key!r}). "
            "Replace it with your own key from https://data.gov.in."
        )

    resource_id = (source.get("DATAGOV_RESOURCE_ID") or DEFAULT_RESOURCE_ID).strip()
    if not resource_id:
        raise ConfigError("DATAGOV_RESOURCE_ID is set but empty.")

    user_agent = (source.get("DATAGOV_USER_AGENT") or "").strip()
    if not user_agent:
        user_agent = f"mandi-forecast/{__import__('mandi_forecast').__version__}"

    raw_rps = (source.get("DATAGOV_RPS") or "").strip()
    try:
        rps = float(raw_rps) if raw_rps else DEFAULT_RPS
    except ValueError as exc:
        raise ConfigError(f"DATAGOV_RPS must be a number, got {raw_rps!r}.") from exc
    if rps <= 0:
        raise ConfigError(f"DATAGOV_RPS must be positive, got {rps}.")
    if rps > MAX_RPS:
        raise ConfigError(
            f"DATAGOV_RPS is {rps}, above the {MAX_RPS} req/sec this project will issue. "
            "The API publishes no ceiling; hammering a free government endpoint is how keys "
            "get revoked."
        )

    return Settings(
        api_key=key,
        resource_id=resource_id,
        user_agent=user_agent,
        rps=rps,
        data_dir=Path(data_dir),
    )
