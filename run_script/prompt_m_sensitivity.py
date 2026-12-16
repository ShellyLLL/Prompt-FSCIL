#!/usr/bin/env python3
"""Train-split-only M sensitivity for Prompt V1.1; never invokes official test loaders."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
M_VALUES = (2, 4, 8, 16, 32, 64)
# Official S0 class pool size, pseudo-S0 size, and real incremental way.
PROTOCOL = {"cub200": (100, 50, 10), "cifar100": (60, 30, 5),
            "mini_imagenet": (60, 30, 5)}
SHOT, QUERY, REF, TRAIN_CAP, INCREMENTS = 5, 5, 10, 25, 2


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_index(path):
    return dict(line.split(maxsplit=1) for line in path.read_text().splitlines() if line.strip())


def resolve_source(dataset, root):
    """Accept the shared root, a dataset-specific root, or a flattened copy."""
    if dataset == "cub200":
        nested = root / "CUB_200_2011"
        candidates = (nested / "CUB_200_2011", nested, root)
        required = ("images.txt", "image_class_labels.txt", "train_test_split.txt")
        for folder in candidates:
            if (folder / "images").is_dir() and all((folder / f).is_file() for f in required):
                return folder
    elif dataset == "cifar100":
        candidates = (root / "CIFAR_100" / "cifar-100-python" / "train",
                      root / "cifar-100-python" / "train", root / "train")
        for path in candidates:
            if path.is_file():
                return path
    elif dataset == "mini_imagenet":
        folders = (root / "miniimagenet", root)
        candidates = tuple(path for folder in folders
                           for path in (folder / "train.csv", folder / "split" / "train.csv"))
        for folder in folders:
            for path in (folder / "train.csv", folder / "split" / "train.csv"):
                if (folder / "images").is_dir() and path.is_file():
                    return folder, path
    else:
        raise ValueError("Unsupported dataset: " + dataset)
    raise FileNotFoundError(
        "{} training source not found (checked: {})".format(dataset, ", ".join(map(str, candidates))))


def source_catalog(dataset, root):
    """Return stable (source_id, original_class_id, location) triples."""
    cap = PROTOCOL[dataset][0]
    if dataset == "cub200":
        folder = resolve_source(dataset, root)
        files = read_index(folder / "images.txt")
        labels = read_index(folder / "image_class_labels.txt")
        train = read_index(folder / "train_test_split.txt")
        return [(files[i], int(labels[i]) - 1, folder / "images" / files[i])
                for i in sorted(files, key=int) if train[i] == "1" and int(labels[i]) <= cap]
    if dataset == "mini_imagenet":
        folder, path = resolve_source(dataset, root)
        cls, records = {}, []
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = csv.reader(handle)
            next(rows)
            for name, wnid in rows:
                label = cls.setdefault(wnid, len(cls))
                if label < cap:
                    records.append((name, label, folder / "images" / name))
        return records
    raise ValueError("CIFAR is read from its official training archive")


def cifar_source(root):
    path = resolve_source("cifar100", root)
    data = path.read_bytes()
    # The official, byte-for-byte archive member only; never deserialize a custom pickle.
    if hashlib.md5(data).hexdigest() != "16019d7e3df5f24257cddd939b257f8d":
        raise ValueError("CIFAR-100 train checksum mismatch: " + str(path))
    raw = pickle.loads(data, encoding="latin1")
    records = [("train:" + str(i), int(c), i) for i, c in enumerate(raw["fine_labels"])
               if int(c) < PROTOCOL["cifar100"][0]]
    return records, raw["data"]


def load_source(dataset, root):
    if dataset == "cifar100":
        return cifar_source(root)
    return source_catalog(dataset, root), None


def make_split(dataset, records, split_seed):
    cap, n_base, way = PROTOCOL[dataset]
    pools, seen = defaultdict(list), set()
    for ident, cls, _ in records:
        if ident in seen:
            raise ValueError("Duplicate source image ID: " + ident)
        seen.add(ident)
        pools[cls].append(ident)
    if set(pools) != set(range(cap)):
        raise ValueError("Expected the original S0 class IDs 0..{}.".format(cap - 1))
    rng = random.Random(split_seed)
    selected = rng.sample(sorted(pools), n_base + way * INCREMENTS)
    split = {"dataset": dataset, "source": "official_training_S0_classes_only",
             "split_seed": split_seed, "base_class": n_base, "way": way, "shot": SHOT,
             "sessions": 1 + INCREMENTS, "query_per_class": QUERY, "classes": []}
    for mapped, old_id in enumerate(selected):
        session = 0 if mapped < n_base else 1 + (mapped - n_base) // way
        available = sorted(pools[old_id])
        required = SHOT + QUERY if session else SHOT + REF + QUERY + QUERY
        if len(available) < required:
            raise ValueError("Original class {} has {} train images; needs at least {}."
                             .format(old_id, len(available), required))
        rng.shuffle(available)
        first = available[:QUERY]
        fit = available[QUERY:QUERY + (SHOT if session else TRAIN_CAP)]
        split["classes"].append({"original_class": old_id, "label": mapped, "session": session,
                                 "train_or_support_ids": fit, "query_ids": first})
    payload = json.dumps(sorted((ident, cls) for ident, cls, _ in records),
                         separators=(",", ":")).encode()
    split["catalog_sha256"] = hashlib.sha256(payload).hexdigest()
    return split


class View:
    def __init__(self, entries, locations, pixels):
        self.entries, self.locations, self.pixels = entries, locations, pixels
        self.targets = [label for _, label in entries]
        self.transform = identity

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        from PIL import Image
        ident, label = self.entries[index]
        loc = self.locations[ident]
        if self.pixels is None:
            with Image.open(loc) as image:
                rgb = image.convert("RGB")
        else:
            rgb = Image.fromarray(self.pixels[loc].reshape(3, 32, 32).transpose(1, 2, 0))
        return self.transform(rgb), label


def identity(image):
    return image


def entries_for(split, session, *, query=False):
    field = "query_ids" if query else "train_or_support_ids"
    return [(ident, cls["label"]) for cls in split["classes"]
            if (cls["session"] <= session if query else cls["session"] == session)
            for ident in cls[field]]


def worker(args):
    records, pixels = load_source(args.dataset, args.dataroot)
    split = read_json(args.split_file)
    if make_split(args.dataset, records, args.split_seed) != split:
        raise RuntimeError("Saved split is not reproducible from this training catalog.")
    locations = {ident: loc for ident, _, loc in records}
    missing = [ident for row in split["classes"]
               for ident in row["query_ids"] + row["train_or_support_ids"]
               if pixels is None and not locations[ident].is_file()]
    if missing:
        raise FileNotFoundError("Training image missing: " + missing[0])

    from train import get_command_line_parser
    from models.base.continual_vsmr_trainer import ContinualVSMRFSCILTrainer
    from utils import set_gpu, set_seed

    flags = get_command_line_parser().parse_args([
        "-dataset", args.dataset, "-dataroot", str(args.dataroot), "-out", str(args.out),
        "-gpu", args.gpu, "-seed", str(args.seed), "-num_workers", str(args.workers),
        "--continual_num_tokens", str(args.m[0]), "--continual_calibration",
        "--continual_calibration_prior", "eb", "--continual_calibration_variance_mode", "additive",
        "--continual_calibration_reference_shots", str(REF), "--continual_calibration_query_shots", str(QUERY),
        "--continual_calibration_old_way", "5",
        "--continual_calibration_variance_weight", "0.1",
        "--continual_history_position_weight", "0.1", "--continual_history_relation_weight", "0.1",
        "--continual_feature_batch_size", str(args.batch_size),
        "--continual_eval_batch_size", str(args.batch_size)])
    if args.smoke:
        flags.epochs_base = flags.epochs_new = 1
        flags.continual_calibration_episodes = 2
        flags.continual_calibration_validation_episodes = 2
        flags.continual_calibration_validate_every = 1

    def setup(flags):
        for key in ("base_class", "way", "shot", "sessions"):
            setattr(flags, key, split[key])
        flags.num_classes = len(split["classes"])
        return flags

    set_gpu(flags)
    set_seed(flags.seed)
    started = time.perf_counter()
    trainer = ContinualVSMRFSCILTrainer(flags, dataset_setup=setup)
    trainer.experiment_config.update(evaluation_protocol="train_only_pseudo_fscil",
                                     official_test_evaluated=False, split_seed=args.split_seed,
                                     split_file=str(args.split_file),
                                     split_sha256=hashlib.sha256(args.split_file.read_bytes()).hexdigest(),
                                     smoke=args.smoke)
    save_json(Path(trainer.save_dir) / "config.json", trainer.experiment_config)

    def view(session, query=False):
        return View(entries_for(split, session, query=query), locations, pixels)

    trainer._train_base(view(0))
    trainer._evaluate(view(0, True), 0)
    for session in range(1, split["sessions"]):
        trainer._incremental_session(view(session), session)
        trainer._evaluate(view(session, True), session)
    result = trainer._write_final_report(time.perf_counter() - started)
    result.update(evaluation_protocol="train_only_pseudo_fscil", official_test_evaluated=False,
                  smoke=args.smoke, dataset=args.dataset, seed=args.seed,
                  M=args.m[0], run_dir=str(trainer.save_dir))
    save_json(args.out / "validation_result.json", result)


def write_table(out, results):
    fields = ["dataset", "M", "status", "seed", "split_seed", "smoke",
              "AA_percent", "PD_percentage_points", "S0_percent", "S1_percent", "S2_percent",
              "prototype_memory_bytes", "elapsed_minutes", "output"]
    with (out / "validation_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in results)


def git_head():
    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                          capture_output=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else None


def preflight_paths(split, records, pixels):
    if pixels is not None:
        return
    paths = {ident: loc for ident, _, loc in records}
    for s in range(split["sessions"]):
        for ident, _ in entries_for(split, s) + entries_for(split, s, query=True):
            if not paths[ident].is_file():
                raise FileNotFoundError(paths[ident])


def run_matrix(args):
    args.out.mkdir(parents=True, exist_ok=False)
    datasets = tuple(PROTOCOL) if args.dataset == "all" else (args.dataset,)
    splits = {}
    for dataset in datasets:
        records, pixels = load_source(dataset, args.dataroot)
        split = make_split(dataset, records, args.split_seed)
        preflight_paths(split, records, pixels)
        splits[dataset] = args.out / (dataset + "_split.json")
        save_json(splits[dataset], split)
        del records, pixels

    save_json(args.out / "matrix_config.json",
              {"datasets": datasets, "M_values": args.m, "seed": args.seed,
               "split_seed": args.split_seed, "dataroot": str(args.dataroot),
               "gpu": args.gpu, "workers": args.workers, "batch_size": args.batch_size,
               "git_commit": git_head(), "smoke": args.smoke, "plan_only": args.plan_only,
               "evaluation_protocol": "train_only_pseudo_fscil",
               "official_test_evaluated": False})
    results = []
    for dataset in datasets:
        for m in args.m:
            dest = args.out / dataset / ("M%02d_seed%d" % (m, args.seed))
            row = {"dataset": dataset, "M": m, "seed": args.seed, "split_seed": args.split_seed,
                   "smoke": args.smoke, "output": str(dest), "status": "planned"}
            results.append(row)
            if args.plan_only:
                continue
            dest.mkdir(parents=True)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--dataset", dataset, "--m", str(m), "--dataroot", str(args.dataroot),
                   "--out", str(dest), "--split-file", str(splits[dataset]), "--gpu", args.gpu,
                   "--seed", str(args.seed), "--split-seed", str(args.split_seed),
                   "--workers", str(args.workers), "--batch-size", str(args.batch_size)]
            if args.smoke:
                cmd.append("--smoke")
            save_json(dest / "command.json", cmd)
            print(f"{dataset} M={m}: {dest / 'console.log'}", flush=True)
            with (dest / "console.log").open("w", encoding="utf-8") as log:
                status = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
            result_path = dest / "validation_result.json"
            row["status"] = "complete" if status == 0 and result_path.is_file() else f"failed_{status}"
            if row["status"] == "complete":
                result = read_json(result_path)
                for key in ("AA_percent", "PD_percentage_points", "prototype_memory_bytes", "elapsed_minutes"):
                    row[key] = result[key]
                for s, accuracy in enumerate(result["session_class_average_accuracy_percent"]):
                    row[f"S{s}_percent"] = accuracy
            write_table(args.out, results)
    write_table(args.out, results)
    return 1 if any(row["status"].startswith("failed") for row in results) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", required=True, type=lambda v: Path(v).expanduser().resolve())
    parser.add_argument("--out", required=True, type=lambda v: Path(v).expanduser().resolve())
    parser.add_argument("--dataset", choices=("all", *PROTOCOL), default="all")
    parser.add_argument("--m", nargs="+", type=int, choices=M_VALUES, default=list(M_VALUES))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan-only", action="store_true", help="Save manifests and matrix; no model import.")
    modes.add_argument("--smoke", action="store_true", help="Short execution check; not evidence for M selection.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--split-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if len(set(args.m)) != len(args.m) or min(args.seed, args.split_seed, args.workers) < 0 or args.batch_size < 1:
        parser.error("M values must be unique; seeds/workers nonnegative and batch size positive.")
    if args.worker:
        if args.dataset == "all" or args.split_file is None or len(args.m) != 1:
            parser.error("Internal worker requires dataset, split file and one M.")
        worker(args)
        return 0
    return run_matrix(args)


if __name__ == "__main__":
    sys.exit(main())
