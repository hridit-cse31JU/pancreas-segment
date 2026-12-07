"""Kaggle remote experiment runner smoke test."""

from pathlib import Path
import shutil
import subprocess
import sys

REPO_URL = "https://github.com/hridit-cse31JU/pancreas-segment.git"
BRANCH = "feature/prac-25d"
REPO_DIR = Path("/kaggle/working/repo")


def clone_repo() -> None:
    """Clone the target branch cleanly into /kaggle/working/repo."""
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)

    cmd = [
        "git",
        "clone",
        "--branch",
        BRANCH,
        "--single-branch",
        REPO_URL,
        str(REPO_DIR),
    ]
    print(f"Cloning {REPO_URL} (branch: {BRANCH}) into {REPO_DIR}...")
    subprocess.run(cmd, check=True)


def print_gpu_info() -> None:
    """Detect and print PyTorch CUDA GPU details."""
    import torch

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            print(f"GPU {idx}: {torch.cuda.get_device_name(idx)}")
    else:
        print("No GPU detected.")


def list_cloned_files() -> None:
    """List all cloned files under /kaggle/working/repo (excluding .git)."""
    files = sorted(
        p.relative_to(REPO_DIR)
        for p in REPO_DIR.rglob("*")
        if p.is_file() and ".git" not in p.parts
    )
    print(f"\nCloned files ({len(files)} total):")
    for rel_path in files:
        print(f"  {rel_path.as_posix()}")


def main() -> None:
    clone_repo()
    print_gpu_info()
    list_cloned_files()


if __name__ == "__main__":
    main()
