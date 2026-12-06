"""CUB-200 launcher for Continual VSMR-Prompt V1.0."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = os.path.abspath(os.path.expanduser(
    os.environ.get("FSCIL_DATA_ROOT", "/data/lx/fscil/data")
))
INDEX_ROOT = os.path.abspath(os.path.expanduser(
    os.environ.get("FSCIL_INDEX_LIST_ROOT", os.path.join(DATA_ROOT, "index_list"))
))

ARGS = [
    "--method", "continual_vsmr",
    "--continual_vit_weights", "imagenet1k",
    "-project", "base",
    "-dataset", "cub200",
    "-vit",
    "-dataroot", DATA_ROOT,
    "--index_list_root", INDEX_ROOT,
    "-gpu", "0",
    "-seed", "1",
    "-epochs_base", "50",
    "-epochs_new", "10",
    "-num_workers", "4",
    "-test_batch_size", "64",
    "--continual_num_prototype_tokens", "16",
    "--continual_kmeans_iterations", "10",
    "--continual_history_position_weight", "0.1",
    "--continual_history_relation_weight", "0.1",
    "--continual_feature_batch_size", "128",
    "--continual_eval_batch_size", "128",
    "-out", "VSMR",
]

if __name__ == "__main__":
    subprocess.run([sys.executable, "train.py"] + ARGS, cwd=str(ROOT), check=True)
