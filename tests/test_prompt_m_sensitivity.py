import argparse
import contextlib
import csv
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "run_script" / "prompt_m_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("prompt_m_sensitivity", PATH)
exp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exp)


def catalog(dataset, samples=28):
    return [(f"{label}/{i}", label, i) for label in range(exp.PROTOCOL[dataset][0])
            for i in range(samples)]


class ProtocolTests(unittest.TestCase):
    def test_train_support_queries_disjoint_and_complete(self):
        for dataset, (cap, base, way) in exp.PROTOCOL.items():
            with self.subTest(dataset=dataset):
                records = catalog(dataset)
                split = exp.make_split(dataset, records, 1)
                self.assertEqual(split, exp.make_split(dataset, list(reversed(records)), 1))
                self.assertEqual(len(split["classes"]), base + 2 * way)
                self.assertEqual(len({c["original_class"] for c in split["classes"]}), base + 2 * way)
                all_ids = set()
                for s in range(3):
                    fit = exp.entries_for(split, s)
                    query = exp.entries_for(split, s, query=True)
                    self.assertEqual(len(fit), base * 23 if s == 0 else way * 5)
                    self.assertEqual({label for _, label in query}, set(range(base + s * way)))
                    fit_ids = {ident for ident, _ in fit}
                    self.assertFalse(fit_ids & all_ids)
                    self.assertFalse(fit_ids & {ident for ident, _ in query})
                    all_ids |= fit_ids

    def test_rejects_duplicate_and_insufficient_samples(self):
        records = catalog("cub200")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            exp.make_split("cub200", records + records[:1], 1)
        with self.assertRaisesRegex(ValueError, "at least"):
            exp.make_split("cub200", catalog("cub200", 24), 1)

    def test_mini_source_only_requires_train_csv(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mini = root / "miniimagenet" / "split"
            mini.mkdir(parents=True)
            (mini.parent / "images").mkdir()
            (mini / "train.csv").write_text("filename,wnid\nfoo.jpg,n2\nbar.jpg,n1\n")
            source = exp.source_catalog("mini_imagenet", root)
            self.assertEqual([(i, label) for i, label, _ in source],
                             [("foo.jpg", 0), ("bar.jpg", 1)])

    def test_cub_source_excludes_test_images(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cub = root / "CUB_200_2011"
            (cub / "images").mkdir(parents=True)
            (cub / "images.txt").write_text("1 train.jpg\n2 test.jpg\n")
            (cub / "image_class_labels.txt").write_text("1 1\n2 1\n")
            (cub / "train_test_split.txt").write_text("1 1\n2 0\n")
            source = exp.source_catalog("cub200", root)
            self.assertEqual([(i, label) for i, label, _ in source], [("train.jpg", 0)])

    def test_server_layout_and_per_dataset_roots(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cub_root = root / "CUB_200_2011"
            cub = cub_root / "CUB_200_2011"
            (cub / "images").mkdir(parents=True)
            (cub / "images.txt").write_text("1 train.jpg\n")
            (cub / "image_class_labels.txt").write_text("1 1\n")
            (cub / "train_test_split.txt").write_text("1 1\n")
            cifar_root = root / "CIFAR_100"
            cifar_train = cifar_root / "cifar-100-python" / "train"
            cifar_train.parent.mkdir(parents=True)
            cifar_train.touch()
            mini = root / "miniimagenet"
            (mini / "images").mkdir(parents=True)
            (mini / "split").mkdir()
            (mini / "split" / "train.csv").touch()
            (mini / "train.csv").touch()
            for given in (root, cub_root, cub):
                self.assertEqual(exp.resolve_source("cub200", given), cub)
                self.assertEqual(exp.source_catalog("cub200", given)[0][2], cub / "images" / "train.jpg")
            for given in (root, cifar_root, cifar_train.parent):
                self.assertEqual(exp.resolve_source("cifar100", given), cifar_train)
            for given in (root, mini):
                self.assertEqual(exp.resolve_source("mini_imagenet", given), (mini, mini / "train.csv"))

    def test_missing_training_source_lists_paths(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(FileNotFoundError, "CIFAR_100/cifar-100-python/train"):
                exp.resolve_source("cifar100", Path(d))

    def test_plan_all_eighteen(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            args = argparse.Namespace(out=out, dataset="all", dataroot=Path(d), split_seed=1,
                seed=1, gpu="0", workers=0, batch_size=16, m=exp.M_VALUES,
                plan_only=True, smoke=False)
            with patch.object(exp, "load_source", side_effect=lambda ds, root: (catalog(ds), object())):
                self.assertEqual(exp.run_matrix(args), 0)
            with (out / "validation_matrix.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 18)
            self.assertTrue(all(r["status"] == "planned" and not r["AA_percent"] for r in rows))
            self.assertEqual(len(list(out.glob("*_split.json"))), 3)

    def test_smoke_worker_uses_pseudo_sessions_and_keeps_outputs_separate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            split_path = root / "split.json"
            reco = catalog("cifar100")
            exp.save_json(split_path, exp.make_split("cifar100", reco, 1))
            runs = []
            def parse_flags(flags):
                return argparse.Namespace(seed=1, continual_num_tokens=int(flags[flags.index("--continual_num_tokens") + 1]))
            class Trainer:
                def __init__(self, flags, *, dataset_setup):
                    self.args = dataset_setup(flags)
                    self.save_dir = str(root)
                    self.experiment_config = {}
                    self.calls = []
                    runs.append(self)
                def _train_base(self, view):
                    self.calls.append(("base", len(view)))
                def _incremental_session(self, view, session):
                    self.calls.append(("train", session, len(view)))
                def _evaluate(self, view, session):
                    self.calls.append(("eval", session, len(view)))
                def _write_final_report(self, elapsed):
                    return {}
            modules = {
                "train": types.SimpleNamespace(get_command_line_parser=lambda: types.SimpleNamespace(parse_args=parse_flags)),
                "models.base.continual_vsmr_trainer": types.SimpleNamespace(ContinualVSMRFSCILTrainer=Trainer),
                "utils": types.SimpleNamespace(set_gpu=lambda x: None, set_seed=lambda x: None),
            }
            args = argparse.Namespace(dataset="cifar100", dataroot=root, split_file=split_path,
                split_seed=1, out=root, gpu="0", seed=1, workers=0, batch_size=16, m=[64], smoke=True)
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules, modules))
                stack.enter_context(patch.object(exp, "load_source", return_value=(reco, object())))
                exp.worker(args)
            self.assertEqual(runs[0].args.epochs_base, 1)
            self.assertEqual(runs[0].args.continual_num_tokens, 64)
            self.assertEqual(runs[0].calls, [("base", 690), ("eval", 0, 150),
                ("train", 1, 25), ("eval", 1, 175), ("train", 2, 25), ("eval", 2, 200)])
            self.assertFalse(exp.read_json(root / "validation_result.json")["official_test_evaluated"])
            self.assertTrue(exp.read_json(root / "validation_result.json")["smoke"])


if __name__ == "__main__":
    unittest.main()
