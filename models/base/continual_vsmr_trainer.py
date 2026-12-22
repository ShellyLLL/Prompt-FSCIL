"""Trainer for the frozen-backbone, class-memory VSMR V1.0 architecture."""
import csv
from dataclasses import asdict
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from dataloader.data_utils import get_base_dataloader, get_new_dataloader, set_up_datasets
from .continual_vsmr import (
    ClassPrototypeMemory,
    spherical_kmeans,
    normalized_class_means,
    pairwise_cosine_matrix,
)
from .continual_vsmr_model import ContinualVSMRViT
from .continual_vsmr_calibration import (
    ChannelWisePrototypeCalibrator, weighted_token_moments, support_channel_variance,
)
from .continual_vsmr_adaptation import fit_fusion_weight, history_penalties, support_loo_scores
from .continual_vsmr_calibration_training import (
    CalibrationConfig, fit_prototype_calibrator, split_calibration_classes, validate_patch_capacity,
)
from .continual_vsmr_metrics import (
    evaluate_session_predictions, summarize_session_metrics,
    write_session_csv, write_confusion_csv, format_session_table,
)


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        if len(item) == 2:
            image, label = item
        elif len(item) == 3:
            image, label, _ = item
        else:
            raise ValueError("Dataset must return (image,label[,metadata]).")
        return image, int(label), int(index)


class ContinualVSMRFSCILTrainer:
    def __init__(self, args, *, dataset_setup=set_up_datasets):
        # The data utilities use these legacy switches internally; they are
        # fixed here and are not exposed as experiment-time architecture options.
        args.vit = True
        args.clip = False
        args.batch_size_base = int(getattr(args, "continual_feature_batch_size", 128))
        args.batch_size_new = 0
        args.test_batch_size = int(getattr(args, "continual_eval_batch_size", 128))
        self.args = dataset_setup(args)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if bool(getattr(args, "continual_require_cuda", False)) and self.device.type != "cuda":
            raise RuntimeError("The selected CUDA GPU is unavailable; refusing CPU fallback.")
        self.seed = max(0, int(getattr(args, "seed", 1)))
        self._seed_everything(self.seed)
        self.num_tokens = int(getattr(args, "continual_num_tokens", 2))
        self.kmeans_iterations = int(getattr(args, "continual_kmeans_iterations", 10))
        self.logit_scale = float(getattr(args, "vsmr_logit_scale", 16.0))
        self._validate_config()
        self.model = ContinualVSMRViT(self.args).to(self.device)
        self.calibrator = None
        self.calibration_metadata = {}
        self.calibrated_class_ids = []
        self.memory = ClassPrototypeMemory(self.num_tokens)
        self.global_prototypes = {}
        self.birth_prototypes = {}
        self.reference_relations = None
        self.reference_relation_classes = []
        self.classes = []
        self.session_records = []
        self.confusion_matrices = {}
        self.timings = {}
        root = getattr(args, "out", None) or "ContinualVSMR"
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        root = root if os.path.isabs(root) else os.path.join(repo_root, "checkpoint", root)
        self.save_dir = os.path.join(
            root, self.args.dataset, "ContinualVSMR_V1",
            "{}_seed{}".format(time.strftime("%Y%m%d_%H%M%S"), self.seed),
        )
        os.makedirs(self.save_dir, exist_ok=True)
        self.metrics_path = os.path.join(self.save_dir, "metrics.jsonl")
        active = {
            "method", "dataset", "dataroot", "index_list_root",
            "base_class", "way", "shot", "sessions", "seed", "gpu",
            "epochs_base", "epochs_new", "num_workers", "out",
            "vsmr_prompt_temperature", "vsmr_logit_scale", "vsmr_lr",
            "vsmr_weight_decay", "continual_prompt_lr", "continual_prompt_weight_decay",
            "continual_global_init", "continual_kmeans_iterations", "continual_history_position_weight",
            "continual_history_relation_weight", "continual_feature_batch_size",
            "continual_eval_batch_size", "continual_num_tokens",
            "continual_score_mode", "continual_freeze_prompt", "continual_skip_checkpoint",
            "continual_require_cuda",
        }
        active.update(k for k in vars(self.args) if k.startswith("continual_calibration"))
        config = {k: v for k, v in vars(self.args).items() if k in active}
        config["backbone_pretrained_weights"] = self.model.backbone.pretrained_weights
        config["prototype_tokens_per_class"] = self.num_tokens
        config["implementation_version"] = "1.2"
        config["attention_mode"] = "cosine"
        config["fusion_fit"] = "base_disjoint_support_query"
        config["incremental_objective"] = "all_seen_ce_and_support_loo_with_rms_history"
        config["seed"] = self.seed
        config["calibration_enabled"] = bool(getattr(self.args, "continual_calibration", False))
        config["calibration_config"] = (asdict(CalibrationConfig.from_args(self.args))
                                        if config["calibration_enabled"] else None)
        self.experiment_config = config
        self._write_json(os.path.join(self.save_dir, "config.json"), config)
        print("[ContinualVSMR] output={}".format(self.save_dir))

    def _validate_config(self):
        score_mode = getattr(self.args, "continual_score_mode", "fused")
        frozen = bool(getattr(self.args, "continual_freeze_prompt", False))
        if score_mode not in ("fused", "global", "context"):
            raise ValueError("Invalid classification score mode.")
        if score_mode == "global" and (not frozen or bool(getattr(self.args, "continual_calibration", False))):
            raise ValueError("Global-only requires fixed Prompt and disabled Context calibration.")
        if bool(getattr(self.args, "continual_calibration", False)):
            CalibrationConfig.from_args(self.args).validate(self.num_tokens)
        positive = {
            "epochs_base": int(self.args.epochs_base),
            "epochs_new": int(self.args.epochs_new),
            "continual_feature_batch_size": int(getattr(
                self.args, "continual_feature_batch_size", 128
            )),
            "continual_eval_batch_size": int(getattr(
                self.args, "continual_eval_batch_size", 128
            )),
            "continual_kmeans_iterations": self.kmeans_iterations,
            "continual_num_tokens": self.num_tokens,
        }
        invalid = {key: value for key, value in positive.items() if value < 1}
        if invalid:
            raise ValueError("VSMR counts/epochs/batch sizes must be positive: {}".format(invalid))
        if not np.isfinite(self.logit_scale) or self.logit_scale <= 0:
            raise ValueError("vsmr_logit_scale must be finite and positive.")
        nonnegative = {
            "continual_history_position_weight": float(getattr(
                self.args, "continual_history_position_weight", 0.1
            )),
            "continual_history_relation_weight": float(getattr(
                self.args, "continual_history_relation_weight", 0.1
            )),
            "continual_prompt_weight_decay": float(getattr(
                self.args, "continual_prompt_weight_decay", 1e-4
            )),
            "vsmr_weight_decay": float(getattr(self.args, "vsmr_weight_decay", 1e-4)),
        }
        invalid = {
            key: value for key, value in nonnegative.items()
            if not np.isfinite(value) or value < 0
        }
        if invalid:
            raise ValueError("VSMR loss weights/weight decay must be finite and non-negative: {}".format(invalid))
        positive_rates = {
            "continual_prompt_lr": float(getattr(self.args, "continual_prompt_lr", 1e-4)),
            "vsmr_lr": float(getattr(self.args, "vsmr_lr", 2e-4)),
        }
        invalid = {
            key: value for key, value in positive_rates.items()
            if not np.isfinite(value) or value <= 0
        }
        if invalid:
            raise ValueError("VSMR learning rates must be finite and positive: {}".format(invalid))

    @staticmethod
    def _seed_everything(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    @staticmethod
    def _write_json(path, value):
        with open(path, "w") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, default=str)

    def _log(self, record):
        record = dict(record, implementation_version="1.2")
        with open(self.metrics_path, "a") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print("[ContinualVSMR] " + json.dumps(record, ensure_ascii=False, sort_keys=True))

    def _eval_transform(self):
        backbone = self.model.backbone
        interpolation = {
            "nearest": transforms.InterpolationMode.NEAREST,
            "bilinear": transforms.InterpolationMode.BILINEAR,
            "bicubic": transforms.InterpolationMode.BICUBIC,
            "lanczos": transforms.InterpolationMode.LANCZOS,
        }.get(str(backbone.input_interpolation).lower())
        if interpolation is None:
            raise ValueError("Unsupported ViT interpolation: {}".format(backbone.input_interpolation))
        resize = int(round(224.0 / float(backbone.input_crop_pct)))
        return transforms.Compose([
            transforms.Resize(resize, interpolation=interpolation),
            transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize(backbone.input_mean, backbone.input_std),
        ])

    def _loader(self, dataset, batch_size):
        workers = int(getattr(self.args, "num_workers", 4))
        return DataLoader(
            IndexedDataset(dataset), batch_size=int(batch_size), shuffle=False,
            num_workers=workers, pin_memory=self.device.type == "cuda",
            persistent_workers=workers > 0,
        )

    @torch.no_grad()
    def _extract(self, dataset, batch_size=None):
        """Extract frozen ViT features into an indexed CPU FP16 staging cache."""
        original = getattr(dataset, "transform", None)
        if original is None:
            raise RuntimeError("Dataset must expose a transform.")
        dataset.transform = self._eval_transform()
        loader = self._loader(
            dataset, batch_size or int(getattr(self.args, "continual_feature_batch_size", 128))
        )
        size = len(dataset)
        cls_cache = patch_cache = labels_cache = None
        started = time.time()
        self.model.eval()
        try:
            for images, labels, indices in tqdm(loader, desc="Frozen ViT feature extraction"):
                cls, patches = self.model.backbone(images.to(self.device, non_blocking=True))
                indices = indices.long().cpu()
                if cls_cache is None:
                    cls_cache = torch.empty((size, cls.shape[-1]), dtype=torch.float16)
                    patch_cache = torch.empty(
                        (size,) + tuple(patches.shape[1:]), dtype=torch.float16
                    )
                    labels_cache = torch.empty(size, dtype=torch.long)
                cls_cache[indices] = cls.detach().cpu().half()
                patch_cache[indices] = patches.detach().cpu().half()
                labels_cache[indices] = torch.as_tensor(labels, dtype=torch.long).cpu()
        finally:
            dataset.transform = original
        if cls_cache is None:
            raise RuntimeError("Cannot extract features from an empty dataset.")
        self.timings["feature_extraction_seconds"] = (
            self.timings.get("feature_extraction_seconds", 0.0) + time.time() - started
        )
        return {"cls": cls_cache, "patches": patch_cache, "labels": labels_cache}

    def _class_tokens(self, patches, labels, classes, *, base_token_means=None):
        memory = ClassPrototypeMemory(self.num_tokens)
        for class_id in classes:
            selected = patches[labels == int(class_id)].reshape(-1, patches.shape[-1])
            if selected.shape[0] < self.num_tokens:
                raise RuntimeError(
                    "Class {} provides {} Patch tokens; at least {} are required."
                    .format(class_id, selected.shape[0], self.num_tokens)
                )
            centres, weights = spherical_kmeans(
                selected, self.num_tokens, self.kmeans_iterations,
                seed=self.seed + int(class_id), device=self.device,
            )
            if base_token_means is not None:
                base_token_means[int(class_id)] = weighted_token_moments(centres[None], weights)[0][0]
            memory.add_class(class_id, centres, weights)
        return memory

    def _global_prototypes_from_features(self, cls, labels, classes):
        projected = self.model.context.global_features(cls.to(self.device, dtype=torch.float32))
        _, prototypes = normalized_class_means(
            projected, labels.to(self.device), torch.tensor(classes, device=self.device)
        )
        return {int(c): p.detach() for c, p in zip(classes, prototypes)}

    def _context_prototypes(self, memory=None):
        memory = memory or self.memory
        tokens, weights, classes = memory.tensors(self.device)
        # Batched mapping keeps exactly the same Q/K/V and Prompt for every class.
        prototypes, _ = self.model.context.project_and_aggregate(tokens, weights)
        return classes, prototypes

    def _global_bank(self, classes):
        return torch.stack([self.global_prototypes[int(c)] for c in classes]).to(self.device)

    def _scores(self, global_features, context_features, classes, context_prototypes, *, global_bank=None):
        if global_bank is None:
            global_bank = self._global_bank(classes)
        global_scores = F.normalize(global_features, dim=-1) @ global_bank.t()
        context_scores = F.normalize(context_features, dim=-1) @ context_prototypes.t()
        return self.model.fusion(
            global_scores * self.logit_scale, context_scores * self.logit_scale
        )

    def _build_birth_and_relation_state(self):
        classes, context_prototypes = self._context_prototypes()
        for row, class_id in enumerate(classes.tolist()):
            if int(class_id) not in self.birth_prototypes:
                self.birth_prototypes[int(class_id)] = context_prototypes[row].detach().cpu().clone()
        self.classes = [int(c) for c in classes.tolist()]
        self.reference_relation_classes = list(self.classes)
        self.reference_relations = pairwise_cosine_matrix(context_prototypes).detach().cpu()

    def _method_name(self):
        return ("BCMPC-VSMR-V1.0" if getattr(self, "calibrator", None) is not None
                else "ContinualVSMR-Prompt-V1.0")

    def _fit_calibration(self, cache, base_token_means=None):
        started = time.time()
        self.calibrator, self.calibration_metadata = fit_prototype_calibrator(
            self.model, cache, CalibrationConfig.from_args(self.args),
            num_tokens=self.num_tokens, iterations=self.kmeans_iterations,
            seed=self.seed, device=self.device, logit_scale=self.logit_scale, log=self._log,
            base_token_means=base_token_means,
            query_batch_size=int(getattr(self.args, "continual_feature_batch_size", 128)),
        )
        self.calibration_metadata["base_classes"] = list(self.classes)
        self.calibrated_class_ids = []
        self.model.assert_incremental_parameter_contract()
        self.timings["calibration_training_seconds"] = time.time() - started
        metadata = self.calibration_metadata
        self._write_json(os.path.join(self.save_dir, "calibration_diagnostics.json"), metadata)
        channels = metadata["channels"]
        with open(os.path.join(self.save_dir, "calibration_channels.csv"), "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["channel", *channels])
            for i, row in enumerate(zip(*channels.values())):
                writer.writerow([i, *row])
        self._log(dict(stage="calibration_selected", **{k: v for k, v in metadata.items() if k != "channels"}))

    def _calibration_checkpoint(self):
        calibrator = getattr(self, "calibrator", None)
        if calibrator is None:
            return None
        if any(p.requires_grad for p in calibrator.parameters()):
            raise RuntimeError("The deployed calibrator must be frozen.")
        expected = [c for c in self.classes if c not in self.calibration_metadata["base_classes"]]
        if self.calibrated_class_ids != expected:
            raise RuntimeError("Calibrated-class provenance does not match novel memory.")
        return {
            "metadata": self.calibration_metadata,
            "state_dict": {k: v.detach().cpu() for k, v in calibrator.state_dict().items()},
            "calibrated_class_ids": list(self.calibrated_class_ids),
        }

    @torch.no_grad()
    def _log_calibration_support_effect(self, cache, raw_new_tokens, new_weights,
                                        new_ids, session, phase):
        """Paired support-only diagnostic under the same current Prompt.

        This is NOT independent Query/test accuracy. Raw tokens are local to
        this session and are never retained in a checkpoint or replay memory.
        """
        classes, calibrated_bank = self._context_prototypes()
        raw_bank = calibrated_bank.clone()
        raw_new, _ = self.model.context.project_and_aggregate(
            raw_new_tokens.to(self.device), new_weights.to(self.device),
        )
        class_list = classes.tolist()
        for row, class_id in enumerate(new_ids.tolist()):
            raw_bank[class_list.index(class_id)] = raw_new[row]
        output = self.model.forward_features(cache["cls"].to(self.device).float(),
                                             cache["patches"].to(self.device).float())
        targets = torch.tensor([class_list.index(int(y)) for y in cache["labels"].tolist()],
                               device=self.device)
        record = {"stage": "calibration_support_effect", "session": session,
                  "phase": phase, "data": "current_support_only"}
        record["new_context_shift_l2"] = float(
            (calibrated_bank[-len(new_ids):] - raw_bank[-len(new_ids):]).norm(dim=-1).mean())
        for name, bank in (("raw", raw_bank), ("calibrated", calibrated_bank)):
            context = output["context_features"] @ bank.t() * self.logit_scale
            fused = self._scores(output["global_features"], output["context_features"],
                                 class_list, bank)
            record[name + "_fused_ce"] = float(F.cross_entropy(fused, targets))
            record[name + "_context_ce"] = float(F.cross_entropy(context, targets))
            record[name + "_context_accuracy"] = float((context.argmax(-1) == targets).float().mean())
            record[name + "_fused_accuracy"] = float((fused.argmax(-1) == targets).float().mean())
        self._log(record)

    @torch.no_grad()
    def _save_checkpoint(self, filename, stage):
        if bool(getattr(self.args, "continual_skip_checkpoint", False)):
            return
        context_classes, context_prototypes = self._context_prototypes()
        class_order = [int(value) for value in context_classes.tolist()]
        if class_order != self.classes:
            raise RuntimeError("Cannot checkpoint inconsistent class-memory order.")
        if self.reference_relation_classes != self.classes:
            raise RuntimeError("Cannot checkpoint a stale Session relation reference.")
        if set(self.global_prototypes) != set(self.classes):
            raise RuntimeError("Cannot checkpoint an incomplete Global prototype bank.")
        if set(self.birth_prototypes) != set(self.classes):
            raise RuntimeError("Cannot checkpoint incomplete immutable Birth prototypes.")
        if self.reference_relations is None or self.reference_relations.shape != (
            len(self.classes), len(self.classes)
        ):
            raise RuntimeError("Cannot checkpoint an invalid Session relation matrix.")
        state = {
            "checkpoint_schema_version": 2,
            "implementation_version": "1.2",
            "attention_mode": "cosine" if self.model.context.cosine_attention else "dot",
            "experiment_config": self._checkpoint_experiment_config(),
            "architecture": "ContinualVSMR-Prompt-V1.0",
            "method": self._method_name(),
            "backbone_pretrained_weights": self.model.backbone.pretrained_weights,
            "calibration": self._calibration_checkpoint(),
            "stage": int(stage),
            "model": self.model.state_dict(),
            "class_prototype_memory": self.memory.state_dict(),
            "global_prototypes": {k: v.detach().cpu() for k, v in self.global_prototypes.items()},
            "birth_prototypes": self.birth_prototypes,
            "reference_relation_classes": self.reference_relation_classes,
            "reference_relations": self.reference_relations,
            "context_prototypes": context_prototypes.detach().cpu(),
            "context_classes": context_classes.detach().cpu(),
            "session_records": self.session_records,
            "timings": self.timings,
        }
        torch.save(state, os.path.join(self.save_dir, filename))

    def _checkpoint_experiment_config(self):
        config = dict(getattr(self, "experiment_config", {}))
        for key in ("dataset", "base_class", "way", "shot", "sessions", "epochs_base", "epochs_new"):
            if hasattr(self.args, key):
                config[key] = getattr(self.args, key)
        config.update(seed=self.seed, prototype_tokens_per_class=self.num_tokens,
                      kmeans_iterations=self.kmeans_iterations, implementation_version="1.2",
                      calibration_enabled=self.calibrator is not None if hasattr(self, "calibrator") else False,
                      calibration_config=getattr(self, "calibration_metadata", {}).get("config"))
        config["continual_num_tokens"] = self.num_tokens
        config["continual_calibration"] = config["calibration_enabled"]
        if config["calibration_config"] is not None:
            for key, value in config["calibration_config"].items():
                if key != "shots":
                    config["continual_calibration_" + key] = value
        return config

    def _train_base(self, trainset):
        started = time.time()
        expected = list(range(int(self.args.base_class)))
        enabled = bool(getattr(self.args, "continual_calibration", False))
        config = CalibrationConfig.from_args(self.args) if enabled else None
        # Cheap metadata preflight before expensive frozen backbone extraction.
        targets = getattr(trainset, "targets", None)
        if targets is not None:
            labels = torch.as_tensor(targets, dtype=torch.long)
            if labels.ndim != 1 or sorted(torch.unique(labels).tolist()) != expected:
                raise RuntimeError("Base labels must be contiguous [0,base_class).")
            if enabled:
                split_calibration_classes(labels, config, self.seed)
            counts = torch.bincount(labels)
            self._log({"stage": "base_preflight", "min_images_per_class": int(counts.min()),
                       "max_images_per_class": int(counts.max()), "mean_images_per_class": float(counts.float().mean()),
                       "required_images_per_class": (config.shots + config.reference_shots + config.query_shots) if enabled else None})
        cache = self._extract(trainset)
        labels = cache["labels"]
        expected = list(range(int(self.args.base_class)))
        observed = sorted(torch.unique(labels).tolist())
        if observed != expected:
            raise RuntimeError("Base labels must be contiguous [0,base_class); got {}.".format(observed))
        if bool(getattr(self.args, "continual_calibration", False)):
            # Fail before expensive Base optimization if independent episodes are impossible.
            split_calibration_classes(labels, config, self.seed)
            validate_patch_capacity(cache, config, self.num_tokens)
        if self.num_tokens > int(self.args.shot) * cache["patches"].shape[1]:
            raise ValueError("Prototype count M exceeds real K-shot Patch capacity.")
        base_token_means = {} if enabled else None
        self.memory = self._class_tokens(cache["patches"], labels, expected, base_token_means=base_token_means)
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=float(getattr(self.args, "vsmr_lr", 2e-4)),
            weight_decay=float(getattr(self.args, "vsmr_weight_decay", 1e-4)),
        )
        epochs = int(self.args.epochs_base)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        batch_size = int(getattr(self.args, "continual_feature_batch_size", 128))
        labels_device = labels.to(self.device)
        classes_device = torch.tensor(expected, device=self.device)
        # Global prototypes are differentiable means of the full Base set.
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            # Construct the complete class bank once per epoch. Reuse its graph
            # across query minibatches and release it on the final backward.
            global_features = self.model.context.global_features(
                cache["cls"].to(self.device, dtype=torch.float32)
            )
            _, global_prototypes = normalized_class_means(
                global_features, labels_device, classes_device
            )
            classes, context_prototypes = self._context_prototypes()
            if [int(c) for c in classes.tolist()] != expected:
                raise RuntimeError("Base class prototype order is invalid.")
            totals, count = 0.0, 0
            for start in range(0, len(labels), batch_size):
                end = min(start + batch_size, len(labels))
                cls = cache["cls"][start:end].to(self.device, dtype=torch.float32)
                patches = cache["patches"][start:end].to(self.device, dtype=torch.float32)
                output = self.model.forward_features(cls, patches)
                global_scores = output["global_features"] @ global_prototypes.t()
                context_scores = output["context_features"] @ context_prototypes.t()
                scores = self.model.fusion(
                    global_scores * self.logit_scale, context_scores * self.logit_scale
                )
                loss = F.cross_entropy(scores, labels_device[start:end])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite Base classification loss.")
                # Exact sample-mean objective over all Base queries.
                (loss * ((end - start) / len(labels))).backward(
                    retain_graph=end < len(labels)
                )
                totals += float(loss.detach()) * (end - start)
                count += end - start
            for name, parameter in self.model.named_parameters():
                if parameter.requires_grad and parameter.grad is not None:
                    if not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError("Non-finite gradient: " + name)
            optimizer.step()
            scheduler.step()
            self._log({
                "stage": "base_train", "epoch": epoch + 1,
                "classification": totals / max(count, 1),
                "fusion_alpha": float(self.model.fusion.alpha.detach()),
                "lr": scheduler.get_last_lr()[0],
            })
        self.model.freeze_for_incremental()
        fusion_fit = fit_fusion_weight(self.model, cache, expected, self._class_tokens,
                                       int(self.args.shot), self.seed, self.device,
                                       batch_size, self.logit_scale)
        if fusion_fit is not None:
            self._log(fusion_fit)
        with torch.no_grad():
            cls = cache["cls"].to(self.device, dtype=torch.float32)
            self.global_prototypes = self._global_prototypes_from_features(cls, labels_device, expected)
            self._build_birth_and_relation_state()
        if bool(getattr(self.args, "continual_calibration", False)):
            self._fit_calibration(cache, base_token_means)
        if bool(getattr(self.args, "continual_freeze_prompt", False)):
            self.model.requires_grad_(False).eval()
        del cache, base_token_means
        self.timings["base_training_seconds_including_calibration"] = time.time() - started
        self._save_checkpoint("continual_vsmr_base.pth", 0)
        self._log({
            "stage": "base_memory", "classes": len(self.memory),
            "tokens_per_class": self.num_tokens, "memory_bytes": self.memory.memory_bytes(),
            "base_seconds": time.time() - started,
        })

    def _incremental_session(self, support_set, session):
        started = time.time()
        if (bool(getattr(self.args, "continual_calibration", False))
                and getattr(self, "calibrator", None) is None):
            raise RuntimeError("BCMPC is enabled but no fitted calibrator is available.")
        if (getattr(self, "calibrator", None) is not None and int(self.args.shot)
                != int(self.calibration_metadata["config"]["shots"])):
            raise RuntimeError("Incremental K-shot setting differs from calibrator training.")
        start_class = int(self.args.base_class) + (session - 1) * int(self.args.way)
        expected = list(range(start_class, start_class + int(self.args.way)))
        labels_np = np.asarray(support_set.targets, dtype=np.int64)
        observed = sorted(np.unique(labels_np).tolist())
        counts = {c: int((labels_np == c).sum()) for c in expected}
        if observed != expected or any(v != int(self.args.shot) for v in counts.values()):
            raise RuntimeError("Session {} must contain exact K-shot classes {}; got {}."
                               .format(session, expected, counts))
        cache = self._extract(support_set)
        old_classes = list(self.classes)
        with torch.no_grad():
            old_context_classes, old_context_prototypes = self._context_prototypes()
        if [int(c) for c in old_context_classes.tolist()] != old_classes:
            raise RuntimeError("Historical class order differs from the prototype bank.")
        if self.reference_relation_classes != old_classes:
            raise RuntimeError("Session relation reference does not cover exactly the historical classes.")
        old_reference_relations = self.reference_relations.to(self.device)
        old_birth = torch.stack([
            self.birth_prototypes[c] for c in old_classes
        ]).to(self.device)
        # Add only class-level prototypes; no historical sample features are retained.
        new_memory = self._class_tokens(cache["patches"], cache["labels"], expected)
        new_tokens, new_weights, new_ids = new_memory.tensors("cpu")
        raw_new_tokens = new_tokens
        if getattr(self, "calibrator", None) is not None:
            if any(p.requires_grad for p in self.calibrator.parameters()):
                raise RuntimeError("Incremental sessions require a frozen calibrator.")
            with torch.no_grad():
                uncertainty = None
                if self.calibration_metadata.get("support_conditioned"):
                    groups = [torch.where(cache["labels"] == c)[0] for c in new_ids.tolist()]
                    uncertainty = support_channel_variance(cache["patches"], groups).to(self.device)
                    gate = self.calibrator.support_gate(uncertainty)
                    self._log({"stage": "calibration_gate", "session": session,
                               "class_ids": new_ids.tolist(), "mean_per_class": gate.mean(-1).tolist()})
                new_tokens = self.calibrator(new_tokens.to(self.device), uncertainty).cpu()
            # Only newly introduced classes pass through BCMPC, once before K/V.
            self.calibrated_class_ids.extend(int(c) for c in new_ids.tolist())
        for row, class_id in enumerate(new_ids.tolist()):
            self.memory.add_class(class_id, new_tokens[row], new_weights[row])
        with torch.no_grad():
            new_global = self._global_prototypes_from_features(
                cache["cls"], cache["labels"], expected
            )
            self.global_prototypes.update(new_global)

        self.model.freeze_for_incremental()
        freeze_prompt = bool(getattr(self.args, "continual_freeze_prompt", False))
        if freeze_prompt:
            self.model.requires_grad_(False).eval()
        if getattr(self, "calibrator", None) is not None:
            self._log_calibration_support_effect(cache, raw_new_tokens, new_weights,
                                                 new_ids, session, "before_prompt_update")
        all_classes = old_classes + expected
        if freeze_prompt:
            # Skip the optimizer and all Prompt-dependent training, not just its nominal LR.
            self._log({"stage": "incremental_skipped", "session": session,
                       "reason": "base_prompt_frozen", "prompt_updates": 0})
        else:
            prompt = self.model.context.shared_prompt
            prompt_start = prompt.detach().clone()
            optimizer = torch.optim.AdamW(
                [prompt], lr=float(getattr(self.args, "continual_prompt_lr", 1e-4)),
                weight_decay=float(getattr(self.args, "continual_prompt_weight_decay", 1e-4)),
            )
            w_pos = float(getattr(self.args, "continual_history_position_weight", 0.1))
            w_rel = float(getattr(self.args, "continual_history_relation_weight", 0.1))
            labels_device = cache["labels"].to(self.device)
            cls_device = cache["cls"].to(self.device, dtype=torch.float32)
            patches_device = cache["patches"].to(self.device, dtype=torch.float32)
            targets = torch.tensor([all_classes.index(int(y)) for y in labels_device.tolist()],
                                   device=self.device, dtype=torch.long)
            # Only Prompt changes; K/V projections and Global features are fixed for this Session.
            with torch.no_grad():
                tokens, token_weights, context_classes = self.memory.tensors(self.device)
                if context_classes.tolist() != all_classes:
                    raise RuntimeError("Context prototype class order is invalid.")
                class_keys, class_values = self.model.context.project_tokens(tokens)
                query_keys, query_values = self.model.context.project_tokens(patches_device)
                global_features = self.model.context.global_features(cls_device)
                global_bank = self._global_bank(all_classes)
                use_loo = int(self.args.shot) > 1
                if use_loo:
                    loo_global = support_loo_scores(global_features, targets, len(old_classes),
                                                    global_bank, self.logit_scale)
                del tokens, patches_device
            for epoch in range(int(self.args.epochs_new)):
                self.model.train()
                optimizer.zero_grad(set_to_none=True)
                # Recompute attention with the current Prompt; never cache Prompt-dependent prototypes.
                context_features, _ = self.model.context.aggregate(query_keys, query_values)
                context_prototypes, _ = self.model.context.aggregate(class_keys, class_values, token_weights)
                scores = self._scores(global_features, context_features, all_classes,
                                      context_prototypes, global_bank=global_bank)
                bank_ce = F.cross_entropy(scores, targets)
                classification = bank_ce
                if use_loo:
                    loo_context = support_loo_scores(context_features, targets, len(old_classes),
                                                     context_prototypes, self.logit_scale)
                    loo_ce = F.cross_entropy(self.model.fusion(loo_global, loo_context), targets)
                    classification = (bank_ce + loo_ce) / 2
                current_old = context_prototypes[:len(old_classes)]
                position, relation = history_penalties(current_old, old_birth,
                    pairwise_cosine_matrix(current_old), old_reference_relations)
                loss = classification + w_pos * position + w_rel * relation
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite Incremental objective.")
                loss.backward()
                if prompt.grad is None or not torch.isfinite(prompt.grad).all():
                    raise FloatingPointError("Shared Prompt gradient is absent or non-finite.")
                for name, parameter in self.model.named_parameters():
                    if name != "context.shared_prompt" and parameter.grad is not None:
                        raise RuntimeError("Frozen parameter received gradient: " + name)
                optimizer.step()
                self._log({
                    "stage": "incremental_train", "session": session, "epoch": epoch + 1,
                    "loss": float(loss.detach()), "classification": float(classification.detach()),
                    "prototype_position": float(position.detach()),
                    "prototype_relation": float(relation.detach()),
                    "prompt_norm": float(prompt.detach().norm()),
                    "prompt_delta_norm": float((prompt.detach() - prompt_start).norm()),
                    "prompt_grad_norm": float(prompt.grad.norm()),
                    "bank_ce": float(bank_ce.detach()),
                    "support_loo_ce": float(loo_ce.detach()) if use_loo else None,
                    "weighted_position": float(w_pos * position.detach()),
                    "weighted_relation": float(w_rel * relation.detach()),
                })
            del class_keys, class_values, query_keys, query_values, token_weights
        with torch.no_grad():
            classes, prototypes = self._context_prototypes()
            if [int(c) for c in classes.tolist()] != all_classes:
                raise RuntimeError("Final class memory order mismatch.")
            for row, class_id in enumerate(expected, start=len(old_classes)):
                self.birth_prototypes[class_id] = prototypes[row].detach().cpu().clone()
            self.classes = all_classes
            self.reference_relation_classes = list(all_classes)
            self.reference_relations = pairwise_cosine_matrix(prototypes).detach().cpu()
        if getattr(self, "calibrator", None) is not None:
            self._log_calibration_support_effect(cache, raw_new_tokens, new_weights,
                                                 new_ids, session, "after_prompt_update")
        del cache
        self.timings["incremental_training_seconds"] = (
            self.timings.get("incremental_training_seconds", 0.0) + time.time() - started
        )
        self._save_checkpoint("continual_vsmr_S{}.pth".format(session), session)
        self._log({
            "stage": "memory_update", "session": session,
            "seen_classes": len(self.classes), "prototype_memory_bytes": self.memory.memory_bytes(),
            "old_context_shift_l2": float(
                (prototypes[:len(old_classes)] - old_context_prototypes).norm(dim=-1).mean()),
            "seconds": time.time() - started,
        })

    @torch.no_grad()
    def _evaluate(self, testset, session):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        original = getattr(testset, "transform", None)
        if original is None:
            raise RuntimeError("Test dataset must expose a transform.")
        testset.transform = self._eval_transform()
        loader = self._loader(
            testset, int(getattr(self.args, "continual_eval_batch_size", 128))
        )
        classes, context_prototypes = self._context_prototypes()
        class_list = classes.tolist()
        global_bank = self._global_bank(class_list)
        predictions, labels_all = [], []
        self.model.eval()
        try:
            for images, labels, _ in tqdm(loader, desc="Evaluate S{}".format(session)):
                cls, patches = self.model.backbone(images.to(self.device, non_blocking=True))
                output = self.model.forward_features(cls, patches)
                scores = self._scores(
                    output["global_features"], output["context_features"],
                    class_list, context_prototypes, global_bank=global_bank,
                )
                predictions.append(scores.argmax(-1).cpu())
                labels_all.append(torch.as_tensor(labels, dtype=torch.long).cpu())
        finally:
            testset.transform = original
        labels = torch.cat(labels_all)
        predictions = torch.cat(predictions)
        seen = int(self.args.base_class) + session * int(self.args.way)
        # FSCIL S_t evaluation is restricted to test examples from classes seen by S_t.
        selected = labels < seen
        labels = labels[selected]
        predictions = predictions[selected]
        metrics = evaluate_session_predictions(
            labels, predictions, int(self.args.base_class), seen, session, int(self.args.way)
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        metrics["evaluation_seconds"] = elapsed
        metrics["evaluated_images"] = int(sum(len(x) for x in labels_all))
        metrics["evaluation_images_per_second"] = metrics["evaluated_images"] / max(elapsed, 1e-12)
        self.timings["evaluation_seconds"] = self.timings.get("evaluation_seconds", 0.0) + elapsed
        metrics["stage"] = "evaluation"
        metrics["method"] = self._method_name()
        metrics["implementation_version"] = "1.2"
        self.confusion_matrices[session] = metrics.pop("confusion_matrix")
        self.session_records.append(metrics)
        self._log(metrics)
        write_confusion_csv(
            os.path.join(self.save_dir, "confusion_S{}.csv".format(session)),
            self.confusion_matrices[session],
        )
        return metrics

    def load_checkpoint(self, checkpoint_path):
        """Restore a self-contained VSMR V1.0 Session checkpoint."""
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if state.get("architecture") != "ContinualVSMR-Prompt-V1.0":
            raise RuntimeError("Checkpoint architecture is not Continual VSMR V1.0.")
        if state.get("backbone_pretrained_weights", "imagenet21k") != "imagenet21k":
            raise RuntimeError("Checkpoint backbone must be frozen ImageNet-21K ViT-B/16.")
        schema = state.get("checkpoint_schema_version", 1)
        if schema not in (1, 2):
            raise RuntimeError("Unsupported checkpoint schema.")
        self.num_tokens = self.memory.num_tokens
        args = getattr(self, "args", None)
        if int(state["class_prototype_memory"]["num_tokens"]) != self.num_tokens:
            raise ValueError("Checkpoint prototype-token count differs from configured M.")
        saved_config = state.get("experiment_config", {})
        if schema == 2:
            if saved_config.get("prototype_tokens_per_class") != self.num_tokens:
                raise RuntimeError("Checkpoint experiment configuration disagrees with memory M.")
            for key in ("dataset", "base_class", "way", "shot", "sessions"):
                if key in saved_config and hasattr(args, key) and saved_config[key] != getattr(args, key):
                    raise ValueError("Checkpoint task configuration mismatch: " + key)
        calibration = state.get("calibration")
        if state.get("method") == "BCMPC-VSMR-V1.0" and calibration is None:
            raise RuntimeError("BCMPC checkpoint is missing its calibration state.")
        self.calibrator = None
        self.calibration_metadata = {}
        self.calibrated_class_ids = []
        if calibration is not None:
            metadata = dict(calibration["metadata"])
            if metadata.get("version") not in (1, 2):
                raise RuntimeError("Unsupported BCMPC checkpoint version.")
            values = dict(metadata["config"])
            if metadata["version"] == 1:
                values.setdefault("prior", "identity")
                values.setdefault("variance_mode", "clamp")
                values.setdefault("variance_eps", 1e-5)
            elif not {"prior", "variance_mode", "variance_eps"} <= values.keys():
                raise RuntimeError("Missing V1.1 calibration configuration.")
            config = CalibrationConfig(**values)
            config.validate(self.num_tokens)
            if metadata.get("num_tokens", self.num_tokens) != self.num_tokens:
                raise RuntimeError("Checkpoint calibration M mismatch.")
            if schema == 2 and saved_config.get("calibration_config") != asdict(config):
                raise RuntimeError("Checkpoint calibration configuration disagrees with metadata.")
            metadata["config"] = asdict(config)
            metadata["num_tokens"] = self.num_tokens
            metadata["effective_prior_weight"] = config.effective_prior_weight
            self.calibrator = ChannelWisePrototypeCalibrator(
                self.model.backbone.embed_dim, config.log_scale_limit,
            ).to(self.device)
            self.calibrator.load_state_dict(calibration["state_dict"], strict=True)
            if metadata.get("support_conditioned"):
                self.calibrator.set_base_within(metadata["channels"]["within_variance"])
            if not bool(self.calibrator._statistics_ready.item()):
                raise RuntimeError("Checkpoint calibrator has no base statistics.")
            if any(not torch.isfinite(value).all() for value in self.calibrator.state_dict().values()):
                raise RuntimeError("Checkpoint calibrator contains non-finite values.")
            self.calibrator.requires_grad_(False).eval()
            self.calibration_metadata = metadata
            self.calibrated_class_ids = [int(c) for c in calibration["calibrated_class_ids"]]
            train_classes = set(metadata["train_classes"])
            validation_classes = set(metadata["validation_classes"])
            if train_classes & validation_classes or (
                train_classes | validation_classes != set(metadata["base_classes"])
            ):
                raise RuntimeError("Checkpoint calibration class split is invalid.")
        if schema == 2 and bool(saved_config.get("calibration_enabled")) != (calibration is not None):
            raise RuntimeError("Checkpoint calibration enabled flag is inconsistent.")
        # Saved strategy is authoritative for restored state; no refitting/recalibration.
        if args is not None:
            args.continual_calibration = calibration is not None
            if calibration is not None:
                for key, value in self.calibration_metadata["config"].items():
                    if key != "shots":
                        setattr(args, "continual_calibration_" + key, value)
        if saved_config:
            self.experiment_config = dict(saved_config)
            self.seed = int(saved_config["seed"])
            self.kmeans_iterations = int(saved_config["kmeans_iterations"])
            if args is not None:
                args.seed = self.seed
                args.continual_kmeans_iterations = self.kmeans_iterations
        attention_mode = state.get("attention_mode", "dot")
        if attention_mode not in ("cosine", "dot"):
            raise ValueError("Unknown checkpoint attention mode.")
        self.model.context.cosine_attention = attention_mode == "cosine"
        self.model.load_state_dict(state["model"], strict=True)
        self.memory.load_state_dict(state["class_prototype_memory"])
        self.global_prototypes = {
            int(key): value.to(self.device)
            for key, value in state["global_prototypes"].items()
        }
        self.birth_prototypes = {
            int(key): value.detach().cpu().clone()
            for key, value in state["birth_prototypes"].items()
        }
        self.reference_relation_classes = [
            int(value) for value in state["reference_relation_classes"]
        ]
        relation = state["reference_relations"]
        self.reference_relations = (
            None if relation is None else relation.detach().cpu().clone()
        )
        self.classes = [int(value) for value in state["context_classes"].tolist()]
        self.session_records = list(state.get("session_records", []))
        self.timings = dict(state.get("timings", {}))
        stage = int(state["stage"])
        if stage >= 0:
            self.model.freeze_for_incremental()
        if self.memory.class_ids != self.classes:
            raise RuntimeError("Checkpoint class memory and class list disagree.")
        # Validate provenance, but never transform already stored historical tokens.
        self._calibration_checkpoint()
        if self.reference_relation_classes != self.classes:
            raise RuntimeError("Checkpoint relation matrix does not cover all seen classes.")
        if self.reference_relations is None or self.reference_relations.shape != (
            len(self.classes), len(self.classes)
        ):
            raise RuntimeError("Checkpoint relation matrix has an invalid shape.")
        if set(self.global_prototypes) != set(self.classes):
            raise RuntimeError("Checkpoint Global prototype bank is incomplete.")
        if set(self.birth_prototypes) != set(self.classes):
            raise RuntimeError("Checkpoint Birth prototype bank is incomplete.")
        saved_context_classes = [
            int(value) for value in state["context_classes"].tolist()
        ]
        if saved_context_classes != self.classes:
            raise RuntimeError("Checkpoint Context prototype class order is invalid.")
        with torch.no_grad():
            _, recomputed_context = self._context_prototypes()
            saved_context = state["context_prototypes"].to(
                device=self.device, dtype=recomputed_context.dtype
            )
            if saved_context.shape != recomputed_context.shape or not torch.allclose(
                saved_context, recomputed_context, atol=2e-3, rtol=2e-3
            ):
                raise RuntimeError("Checkpoint Context prototypes disagree with memory and Prompt.")
            recomputed_relations = pairwise_cosine_matrix(recomputed_context).cpu()
            if not torch.allclose(
                self.reference_relations.float(), recomputed_relations.float(),
                atol=2e-3, rtol=2e-3
            ):
                raise RuntimeError("Checkpoint Session relation matrix is inconsistent.")
        return stage

    def _write_final_report(self, elapsed):
        expected = int(self.args.sessions)
        if len(self.session_records) != expected:
            raise RuntimeError("Refusing to report incomplete S0..ST metrics.")
        summary = summarize_session_metrics(self.session_records)
        summary.update({
            "stage": "summary", "method": self._method_name(), "implementation_version": "1.2",
            "elapsed_minutes": float(elapsed / 60.0),
            "fusion_alpha": float(self.model.fusion.alpha.detach()),
            "calibrator_selected_step": getattr(self, "calibration_metadata", {}).get("selected_step"),
            "prototype_memory_bytes": self.memory.memory_bytes(),
            "prototype_tokens_per_class": self.num_tokens,
            "score_mode": getattr(self.args, "continual_score_mode", "fused"),
            "prompt_adaptation_enabled": not bool(getattr(self.args, "continual_freeze_prompt", False)),
            "timings": self.timings,
        })
        self._log(summary)
        write_session_csv(os.path.join(self.save_dir, "session_metrics.csv"), self.session_records)
        self._write_json(os.path.join(self.save_dir, "session_metrics.json"), self.session_records)
        self._write_json(os.path.join(self.save_dir, "summary.json"), summary)
        with open(os.path.join(self.save_dir, "summary.txt"), "w") as handle:
            handle.write(format_session_table(self.session_records) + "\n")
        self._save_checkpoint(
            "continual_vsmr_final.pth", int(self.args.sessions) - 1
        )
        print("\n" + format_session_table(self.session_records))
        return summary

    def train(self):
        started = time.time()
        trainset, _, base_testloader = get_base_dataloader(self.args)
        self._train_base(trainset)
        self._evaluate(base_testloader.dataset, 0)
        for session in range(1, int(self.args.sessions)):
            support_set, _, session_testloader = get_new_dataloader(self.args, session)
            self._incremental_session(support_set, session)
            self._evaluate(session_testloader.dataset, session)
        return self._write_final_report(time.time() - started)
