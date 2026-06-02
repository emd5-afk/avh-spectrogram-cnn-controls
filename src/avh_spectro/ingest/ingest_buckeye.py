from __future__ import annotations

from pathlib import Path

import yaml

from avh_spectro.auth import get_buckeye_credentials
from avh_spectro.paths import PROJECT_ROOT


def load_buckeye_config(config_path: Path) -> dict:
	with config_path.open("r", encoding="utf-8") as handle:
		config = yaml.safe_load(handle)
	return config["data_sources"]["buckeye"]


def download_buckeye_mirror(
	*,
	config: str = "configs/data_sources.yaml",
	repo_id: str | None = None,
	root: str | None = None,
	revision: str | None = None,
	allow_patterns: list[str] | None = None,
	acknowledge_license: bool = False,
	skip_credential_check: bool = False,
	dry_run: bool = False,
) -> Path:
	from huggingface_hub import snapshot_download

	config_path = PROJECT_ROOT / config
	buckeye_config = load_buckeye_config(config_path)

	if buckeye_config.get("verify_license_before_use", False) and not acknowledge_license:
		raise RuntimeError(
			"Buckeye download aborted. Re-run with license acknowledgement after verifying your Buckeye access terms."
		)

	resolved_repo_id = repo_id or buckeye_config["hf_mirror"]
	local_root = PROJECT_ROOT / (root or buckeye_config["root"])

	if not skip_credential_check:
		credentials = get_buckeye_credentials(
			username_env=buckeye_config.get("username_env", "BUCKEYE_USERNAME"),
			password_env=buckeye_config.get("password_env", "BUCKEYE_PASSWORD"),
		)
		print(f"Buckeye credentials loaded for: {credentials.username}")

	if dry_run:
		print("Buckeye dry run. No files will be downloaded.")
		print(f"Repo id: {resolved_repo_id}")
		print(f"Local root: {local_root}")
		print(f"Revision: {revision or 'default'}")
		print(f"Allow patterns: {allow_patterns or ['<all files>']}")
		return local_root

	snapshot_download(
		repo_id=resolved_repo_id,
		repo_type="dataset",
		local_dir=str(local_root),
		local_dir_use_symlinks=False,
		revision=revision,
		allow_patterns=allow_patterns,
	)

	print(f"Downloaded Buckeye mirror from {resolved_repo_id} to {local_root}")
	return local_root
