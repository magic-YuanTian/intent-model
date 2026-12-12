"""Upload the checkpoints and the model card to the Hugging Face Hub.   python release/upload_hf.py <user-or-org>/<name> [--public]

Needs a login first (`huggingface-cli login`). The repository is created private unless --public is given.
"""
import pathlib, sys
from huggingface_hub import HfApi

repo, public = sys.argv[1], "--public" in sys.argv
root = pathlib.Path(__file__).resolve().parent.parent
api = HfApi()
api.create_repo(repo, private=not public, exist_ok=True)
api.upload_file(path_or_fileobj=str(root / "release" / "MODEL_CARD.md"), path_in_repo="README.md", repo_id=repo)
for name in ("joint_EU10.pt", "joint_EL10.pt", "joint_AX10.pt"):
    p = root / ".cache" / name
    if p.exists():
        print("uploading", name, p.stat().st_size // 2**20, "MB"); api.upload_file(path_or_fileobj=str(p), path_in_repo=name, repo_id=repo)
print("done:", f"https://huggingface.co/{repo}")
