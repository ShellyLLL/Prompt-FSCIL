"""Class-disjoint, base-only episodic BCMPC training; no persistent feature replay.

This stage freezes *all* VSMR parameters. Only novel prototype tokens are
transformed; image features and pseudo-old candidates remain uncalibrated.
Support / Reference / Query image indices never overlap within an episode.
"""
from dataclasses import asdict, dataclass
import math

import torch
import torch.nn.functional as F

from .continual_vsmr import spherical_kmeans
from .continual_vsmr_calibration import (
    ChannelWisePrototypeCalibrator, empirical_bayes_channel_prior,
    prototype_moment_losses, weighted_token_moments,
)


@dataclass(frozen=True)
class CalibrationConfig:
    shots: int = 5
    reference_shots: int = 10
    query_shots: int = 15
    way: int = 5
    old_way: int = 5
    episodes: int = 200
    validation_episodes: int = 10
    validate_every: int = 20
    validation_fraction: float = 0.2
    lr: float = 1e-3
    mean_weight: float = 1.0
    variance_weight: float = 0.1
    query_weight: float = 1.0
    prior_weight: float = 1e-3
    prior: str = "identity"
    log_scale_limit: float = 1.5

    @classmethod
    def from_args(cls, args):
        defaults = cls()
        values = {
            key: getattr(args, "continual_calibration_" + key, value)
            for key, value in asdict(defaults).items() if key != "shots"
        }
        return cls(shots=int(getattr(args, "shot", 5)), **values)

    def validate(self):
        for key in ("shots", "reference_shots", "query_shots", "way", "old_way",
                    "episodes", "validation_episodes", "validate_every"):
            value = getattr(self, key)
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError("Calibration {} must be a positive integer.".format(key))
        if not 0 < self.validation_fraction < 1:
            raise ValueError("Calibration validation_fraction must lie in (0,1).")
        for key in ("lr", "log_scale_limit"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError("Calibration {} must be finite and positive.".format(key))
        for key in ("mean_weight", "variance_weight", "query_weight", "prior_weight"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError("Calibration {} must be finite and non-negative.".format(key))
        if self.mean_weight + self.variance_weight + self.query_weight <= 0:
            raise ValueError("At least one calibration data loss must have positive weight.")
        if self.prior not in ("identity", "eb"):
            raise ValueError("Calibration prior must be identity or eb.")


def split_calibration_classes(labels, config, seed):
    """Both candidates and statistics obey this calibrator-level class split."""
    config.validate()
    classes = torch.unique(labels.cpu(), sorted=True)
    needed = config.way + config.old_way
    val_count = max(needed, int(round(len(classes) * config.validation_fraction)))
    if len(classes) - val_count < needed:
        raise ValueError("Calibration needs at least {} base classes for disjoint "
                         "train/validation candidate pools.".format(2 * needed))
    generator = torch.Generator().manual_seed(int(seed))
    shuffled = classes[torch.randperm(len(classes), generator=generator)].tolist()
    train, validation = sorted(shuffled[val_count:]), sorted(shuffled[:val_count])
    total = config.shots + config.reference_shots + config.query_shots
    for class_id in train + validation:
        count = int((labels == class_id).sum())
        if count < total:
            raise ValueError("Calibration class {} has {} images; disjoint "
                             "Support/Reference/Query need {}.".format(class_id, count, total))
    return train, validation


def sample_calibration_episode(labels, classes, config, generator):
    """Return ephemeral indices, with novel classes first in candidate order."""
    if len(classes) < config.way + config.old_way:
        raise ValueError("Not enough calibration candidate classes.")
    order = torch.randperm(len(classes), generator=generator).tolist()
    selected = [int(classes[i]) for i in order[:config.way + config.old_way]]
    splits = []
    total = config.shots + config.reference_shots + config.query_shots
    for class_id in selected:
        indices = torch.nonzero(labels.cpu() == class_id, as_tuple=False).flatten()
        if len(indices) < total:
            raise ValueError("Not enough images for disjoint calibration splits.")
        indices = indices[torch.randperm(len(indices), generator=generator)[:total]]
        splits.append({
            "support": indices[:config.shots],
            "reference": indices[config.shots:config.shots + config.reference_shots],
            "query": indices[config.shots + config.reference_shots:],
        })
    return selected, splits


def _cluster(patches, indices, tokens, iterations, seed, device):
    features = patches[indices].reshape(-1, patches.shape[-1])
    return spherical_kmeans(features, tokens, iterations, seed=seed, device=device)


@torch.no_grad()
def _training_statistics(cache, classes, config, tokens, iterations, seed, device):
    """Equal class weighting; EB noise uses images as sampling units."""
    token_means, image_means, image_variances = [], [], []
    for class_id in classes:
        indices = torch.nonzero(cache["labels"] == class_id, as_tuple=False).flatten()
        centres, weights = _cluster(cache["patches"], indices, tokens, iterations,
                                    seed + class_id, device)
        mean, _ = weighted_token_moments(centres[None], weights)
        token_means.append(mean[0])
        per_image = cache["patches"][indices].float().mean(dim=1)
        image_means.append(per_image.mean(dim=0))
        image_variances.append(per_image.var(dim=0, unbiased=False))
    base_mean = torch.stack(token_means).mean(dim=0)
    _, eb = empirical_bayes_channel_prior(torch.stack(image_means),
                                         torch.stack(image_variances), shots=config.shots)
    return base_mean, eb if config.prior == "eb" else torch.ones_like(base_mean)


def _episode_objective(model, calibrator, cache, episode, config,
                       num_tokens, iterations, seed, device, logit_scale):
    classes, splits = episode
    raw, weights, reference, reference_weights, query_indices = [], [], [], [], []
    for row, (class_id, split) in enumerate(zip(classes, splits)):
        indices = split["support"] if row < config.way else torch.cat([
            split["support"], split["reference"]
        ])
        centres, mass = _cluster(cache["patches"], indices, num_tokens, iterations,
                                 seed + class_id, device)
        raw.append(centres)
        weights.append(mass)
        if row < config.way:
            centres_r, mass_r = _cluster(cache["patches"], split["reference"],
                                         num_tokens, iterations, seed + class_id, device)
            reference.append(centres_r)
            reference_weights.append(mass_r)
        query_indices.append(split["query"])
    raw = torch.stack(raw).to(device)
    weights = torch.stack(weights).to(device)
    calibrated = calibrator(raw[:config.way])
    # Freezing the mapping must NOT cut gradients from class tokens to phi.
    candidates = torch.cat([calibrated, raw[config.way:]], dim=0)
    prototypes, _ = model.context.project_and_aggregate(candidates, weights)
    query_indices = torch.cat(query_indices)
    targets = torch.arange(len(classes), device=device).repeat_interleave(config.query_shots)
    with torch.no_grad():
        output = model.forward_features(cache["cls"][query_indices].to(device).float(),
                                        cache["patches"][query_indices].to(device).float())
        raw_prototypes, _ = model.context.project_and_aggregate(raw, weights)
        # Fused scores are diagnostics only; context CE trains the calibrator.
        globals_ = []
        for split in splits:
            indices = torch.cat([split["support"], split["reference"]])
            # Novel global prototypes use only the K-shot Support, as deployed.
            if len(globals_) < config.way:
                indices = split["support"]
            features = model.context.global_features(cache["cls"][indices].to(device).float())
            globals_.append(F.normalize(features.mean(dim=0), dim=-1))
        global_scores = output["global_features"] @ torch.stack(globals_).t() * logit_scale
        raw_scores = output["context_features"] @ raw_prototypes.t() * logit_scale
    scores = output["context_features"] @ prototypes.t() * logit_scale
    query_loss = F.cross_entropy(scores, targets)
    mean_loss, variance_loss = prototype_moment_losses(
        calibrated, weights[:config.way], torch.stack(reference).to(device),
        torch.stack(reference_weights).to(device),
    )
    loss = (config.mean_weight * mean_loss + config.variance_weight * variance_loss
            + config.query_weight * query_loss + config.prior_weight * calibrator.prior_loss())
    with torch.no_grad():
        raw_mean, raw_var = prototype_moment_losses(
            raw[:config.way], weights[:config.way], torch.stack(reference).to(device),
            torch.stack(reference_weights).to(device),
        )
        correct = scores.argmax(dim=-1) == targets
        novel = targets < config.way
        fused = model.fusion(global_scores, scores.detach())
        raw_fused = model.fusion(global_scores, raw_scores)
        metrics = {
            "loss": float(loss.detach()), "mean_error": float(mean_loss.detach()),
            "log_variance_error": float(variance_loss.detach()),
            "raw_mean_error": float(raw_mean), "raw_log_variance_error": float(raw_var),
            "context_query_ce": float(query_loss.detach()),
            "raw_context_query_ce": float(F.cross_entropy(raw_scores, targets)),
            "context_accuracy": float(correct.float().mean()),
            "new_context_accuracy": float(correct[novel].float().mean()),
            "old_context_accuracy": float(correct[~novel].float().mean()),
            "raw_context_accuracy": float((raw_scores.argmax(-1) == targets).float().mean()),
            "fused_accuracy": float((fused.argmax(-1) == targets).float().mean()),
            "raw_fused_accuracy": float((raw_fused.argmax(-1) == targets).float().mean()),
        }
    return loss, metrics


def fit_prototype_calibrator(model, cache, config, *, num_tokens=16, iterations=10,
                              seed=1, device="cpu", logit_scale=16.0, log=None):
    """Fit on base-train classes and select by held-out Context query CE.

    Identity is a selection candidate. Validation episodes repeat exactly at
    every selection step. The returned metadata contains no image features or
    per-image indices. All original VSMR trainability flags are restored.
    """
    config.validate()
    train_classes, validation_classes = split_calibration_classes(cache["labels"], config, seed)
    device = torch.device(device)
    calibrator = ChannelWisePrototypeCalibrator(cache["patches"].shape[-1],
                                               config.log_scale_limit).to(device)
    flags = [p.requires_grad for p in model.parameters()]
    mode = model.training
    model.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    model.eval()
    emit = log or (lambda record: None)
    try:
        mean, prior = _training_statistics(cache, train_classes, config, num_tokens,
                                           iterations, seed, device)
        calibrator.set_base_statistics(mean, prior)
        optimizer = torch.optim.Adam(calibrator.parameters(), lr=config.lr)

        @torch.no_grad()
        def validate(step):
            generator = torch.Generator().manual_seed(seed + 1_000_003)
            totals = {}
            for _ in range(config.validation_episodes):
                episode = sample_calibration_episode(cache["labels"], validation_classes,
                                                      config, generator)
                _, metrics = _episode_objective(model, calibrator, cache, episode, config,
                                                num_tokens, iterations, seed, device, logit_scale)
                for key, value in metrics.items():
                    if not math.isfinite(value):
                        raise FloatingPointError("Non-finite calibration validation metric: " + key)
                    totals[key] = totals.get(key, 0.0) + value / config.validation_episodes
            emit(dict(totals, stage="calibration_validation", step=step))
            return totals

        baseline = validate(0)
        best_metrics, best_step = baseline, 0
        best_state = {k: v.detach().cpu().clone() for k, v in calibrator.state_dict().items()}
        generator = torch.Generator().manual_seed(seed + 2_000_003)
        for step in range(1, config.episodes + 1):
            optimizer.zero_grad(set_to_none=True)
            episode = sample_calibration_episode(cache["labels"], train_classes, config, generator)
            loss, metrics = _episode_objective(model, calibrator, cache, episode, config,
                                            num_tokens, iterations, seed, device, logit_scale)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite calibration objective.")
            loss.backward()
            for name, parameter in calibrator.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError("Missing/non-finite calibrator gradient: " + name)
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("Calibration must not update any VSMR parameter.")
            optimizer.step()
            emit(dict(metrics, stage="calibration_train", step=step))
            if step % config.validate_every == 0 or step == config.episodes:
                metrics = validate(step)
                if metrics["context_query_ce"] < best_metrics["context_query_ce"]:
                    best_metrics, best_step = metrics, step
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in calibrator.state_dict().items()}
        calibrator.load_state_dict(best_state)
        calibrator.zero_grad(set_to_none=True)
        calibrator.requires_grad_(False).eval()
        metadata = {
            "version": 1, "config": asdict(config), "train_classes": train_classes,
            "validation_classes": validation_classes, "selected_step": best_step,
            "identity_validation": baseline, "selected_validation": best_metrics,
            "selection_metric": "context_query_ce", "seed": int(seed),
        }
        return calibrator, metadata
    finally:
        for parameter, flag in zip(model.parameters(), flags):
            parameter.requires_grad_(flag)
        model.train(mode)
