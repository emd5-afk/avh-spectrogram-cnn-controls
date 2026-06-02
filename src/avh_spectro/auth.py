from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from avh_spectro.paths import PROJECT_ROOT


@dataclass(frozen=True)
class BuckeyeCredentials:
    username: str
    password: str


def load_local_env(env_path: Path | None = None) -> None:
    load_dotenv(env_path or (PROJECT_ROOT / ".env"), override=False)


def get_buckeye_credentials(
    username_env: str = "BUCKEYE_USERNAME",
    password_env: str = "BUCKEYE_PASSWORD",
) -> BuckeyeCredentials:
    load_local_env()

    username = os.getenv(username_env)
    password = os.getenv(password_env)
    if not username or not password:
        missing = [
            env_name
            for env_name, value in ((username_env, username), (password_env, password))
            if not value
        ]
        raise RuntimeError(
            "Missing Buckeye credentials in environment: " + ", ".join(missing)
        )

    return BuckeyeCredentials(username=username, password=password)