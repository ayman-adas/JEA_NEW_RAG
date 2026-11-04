"""
Download BGE-M3 and BGE-Reranker-v2-M3 offline models.

Usage:
  python -m src.kb_ingestor.download_models
  python -m src.kb_ingestor.download_models --mirror
  python -m src.kb_ingestor.download_models --force
"""

import argparse
import os
import sys

# Force online mode and standard HTTP transport (disables xet rust client that fails on slim debian without CA bundle)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"

try:
    import certifi
    cert_path = certifi.where()
    if os.path.exists(cert_path):
        os.environ["SSL_CERT_FILE"] = cert_path
        os.environ["REQUESTS_CA_BUNDLE"] = cert_path
except Exception:
    pass

try:
    import huggingface_hub.constants
    huggingface_hub.constants.HF_HUB_OFFLINE = False
    huggingface_hub.constants.HF_HUB_DISABLE_XET = True
except Exception:
    pass

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Detect container vs host path
if Path("/app/models").parent.exists() and str(BASE_DIR).startswith("/app"):
    MODELS_BASE = Path("/app/models")
else:
    MODELS_BASE = BASE_DIR / "models"

MODELS_CONFIG = [
    {
        "name": "BGE-M3 Embedding Model",
        "repo_id": "BAAI/bge-m3",
        "dir_name": "bge-m3",
    },
    {
        "name": "BGE-Reranker-v2-M3 Reranker Model",
        "repo_id": "BAAI/bge-reranker-v2-m3",
        "dir_name": "bge-reranker-v2-m3",
    },
]


def is_model_complete(model_dir: Path) -> bool:
    """Check if model directory has config and weight files."""
    if not model_dir.exists():
        return False
    has_config = (model_dir / "config.json").exists()
    has_weights = any(
        (model_dir / f).exists()
        for f in ["pytorch_model.bin", "model.safetensors"]
    )
    return has_config and has_weights


def download_single_model(repo_id: str, target_dir: Path, use_mirror: bool = False, force: bool = False) -> bool:
    import huggingface_hub.constants
    huggingface_hub.constants.HF_HUB_OFFLINE = False
    huggingface_hub.constants.HF_HUB_DISABLE_XET = True
    try:
        import certifi
        cert_path = certifi.where()
        if os.path.exists(cert_path):
            os.environ["SSL_CERT_FILE"] = cert_path
            os.environ["REQUESTS_CA_BUNDLE"] = cert_path
    except Exception:
        pass
    from huggingface_hub import snapshot_download

    if not force and is_model_complete(target_dir):
        print(f"  [OK] Model '{repo_id}' already fully downloaded at: {target_dir}")
        return True

    target_dir.mkdir(parents=True, exist_ok=True)
    endpoints = ["https://hf-mirror.com", "https://huggingface.co"] if use_mirror else ["https://huggingface.co", "https://hf-mirror.com"]

    for ep in endpoints:
        print(f"  --> Downloading '{repo_id}' from endpoint: {ep}")
        os.environ["HF_ENDPOINT"] = ep
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(target_dir),
                local_dir_use_symlinks=False,
                resume_download=True,
            )
            if is_model_complete(target_dir):
                print(f"  [SUCCESS] Successfully downloaded '{repo_id}' to: {target_dir}")
                return True
        except Exception as exc:
            print(f"  [WARNING] Endpoint '{ep}' failed: {exc}")

    print(f"  [ERROR] Failed to download '{repo_id}' from all endpoints.")
    return False


def main():
    parser = argparse.ArgumentParser(description="Download BGE models for JEA RAG")
    parser.add_argument("--mirror", action="store_true", help="Prioritize hf-mirror.com")
    parser.add_argument("--force", action="store_true", help="Force redownload even if model exists")
    args = parser.parse_args()

    print("=" * 65)
    print("   BGE Offline Model Downloader for JEA RAG Service")
    print(f"   Target Directory: {MODELS_BASE}")
    print("=" * 65)

    all_success = True
    for item in MODELS_CONFIG:
        print(f"\nProcessing: {item['name']} ({item['repo_id']})")
        target_path = MODELS_BASE / item["dir_name"]
        ok = download_single_model(
            repo_id=item["repo_id"],
            target_dir=target_path,
            use_mirror=args.mirror,
            force=args.force,
        )
        if not ok:
            all_success = False

    print("\n" + "=" * 65)
    if all_success:
        print("  All models are downloaded and ready.")
        print("  You can now run: python -m src.kb_ingestor.batch_ingest --index-only")
    else:
        print("  Some models failed to download. Please check network connectivity.")
    print("=" * 65)
    sys.exit(0 if all_success else 1)


if __name__ == "__main__":
    main()

