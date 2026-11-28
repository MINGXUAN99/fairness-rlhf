"""Publish one completed PKU reward-model export to Hugging Face."""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi


def publish_reward(output: Path, repo_id: str):
    for filename in ("config.json", "tokenizer_config.json", "run_config.json", "test_results.json"):
        if not (output / filename).is_file():
            raise ValueError(f"Missing {output / filename}")
    weights = output / "model.safetensors"
    if not weights.is_file():
        index = json.loads((output / "model.safetensors.index.json").read_text())
        for shard in set(index["weight_map"].values()):
            if not (output / shard).is_file():
                raise ValueError(f"Missing model shard {shard}")

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo_id, repo_type="model", folder_path=output,
        ignore_patterns=["hub_upload.json", "training_args.bin", "checkpoint-*/*"],
        commit_message="Publish trained PKU reward model and evaluation metrics",
    )
    receipt = {"repo_id": repo_id, "revision": commit.oid, "url": commit.commit_url}
    (output / "hub_upload.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(commit.commit_url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--repo_id", required=True)
    args = parser.parse_args()
    publish_reward(args.output_dir, args.repo_id)
