from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, create_repo, upload_folder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload a trained LoRA adapter or merged model to Hugging Face.")
    parser.add_argument("--local-dir", default="outputs/qwen3-4b-emotion-lora")
    parser.add_argument("--repo-id", default="heyunzhen/qwen3-4b-emotion-dialogue-lora")
    parser.add_argument("--repo-type", default="model", choices=["model", "dataset", "space"])
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--commit-message", default="Upload emotion dialogue model")
    parser.add_argument("--allow-patterns", default=None, help="Comma-separated upload allow patterns.")
    parser.add_argument("--ignore-patterns", default="checkpoint-*,runs/*,wandb/*,*.tmp")
    return parser.parse_args()


def split_patterns(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    args = parse_args()
    local_dir = Path(args.local_dir)
    if not local_dir.exists():
        raise FileNotFoundError(f"Local directory does not exist: {local_dir}")

    api = HfApi()
    user = api.whoami()
    print(f"Authenticated as: {user.get('name', 'unknown')}")

    create_repo(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        private=args.private,
        exist_ok=True,
    )
    upload_folder(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        folder_path=str(local_dir),
        commit_message=args.commit_message,
        allow_patterns=split_patterns(args.allow_patterns),
        ignore_patterns=split_patterns(args.ignore_patterns),
    )
    print(f"Uploaded {local_dir} to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
