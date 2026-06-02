from __future__ import annotations


def main() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="CASPER-SSSD/CASPER",
        repo_type="dataset",
        local_dir="data/raw/casper",
        local_dir_use_symlinks=False,
    )


if __name__ == "__main__":
    main()
