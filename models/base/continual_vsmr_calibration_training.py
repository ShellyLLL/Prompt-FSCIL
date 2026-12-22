"""Class-disjoint, base-only episodic BCMPC training; no persistent feature replay.

This stage freezes *all* VSMR parameters. Only novel prototype tokens are
transformed; image features and pseudo-old candidates remain uncalibrated.
Support / Reference / Query image indices never overlap within an episode.
"""
from dataclasses import asdict, dataclass
import math
import time

import torch
import torch.nn.functional as F

from .continual_vsmr import spherical_kmeans
from .continual_vsmr_calibration import (
    ChannelWisePrototypeCalibrator, empirical_bayes_channel_prior,
    moment_losses_from_stats, weighted_token_moments, support_channel_variance,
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
    prior: str = "eb"
    variance_mode: str = "additive"
    variance_eps: float = 1e-5
    log_scale_limit: float = 1.5

    @classmethod
    def from_args(cls, args):
        defaults = cls()
        values = {
            key: getattr(args, "continual_calibration_" + key, value)
            for key, value in asdict(defaults).items() if key != "shots"
        }
        values["way"] = getattr(args, "continual_calibration_way", None)
        if values["way"] is None:
            values["way"] = int(getattr(args, "way", 5))
        return cls(shots=int(getattr(args, "shot", 5)), **values)

    def validate(self, num_tokens=None):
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
        if self.prior not in ("identity", "eb", "none"):
            raise ValueError("Calibration prior must be identity, eb or none.")
        if self.variance_mode not in ("additive", "clamp"):
            raise ValueError("Invalid calibration variance mode.")
        if (not math.isfinite(self.variance_eps) or not
                torch.finfo(torch.float32).tiny <= self.variance_eps <= torch.finfo(torch.float32).max):
            raise ValueError("Variance epsilon must be finite, positive and representable in FP32.")
        if self.log_scale_limit >= 80:
            raise ValueError("Log-scale limit must be less than 80 for FP32 safety.")
        if num_tokens == 1 and self.mean_weight + self.query_weight <= 0:
            raise ValueError("M=1 has zero variance; require a mean or query data loss.")

    @property
    def effective_prior_weight(self):
        return 0.0 if self.prior == "none" else self.prior_weight


def validate_patch_capacity(cache, config, num_tokens):
    if num_tokens < 1 or num_tokens > min(config.shots, config.reference_shots) * cache["patches"].shape[1]:
        raise ValueError("Prototype count M exceeds Support/Reference Patch capacity or is non-positive.")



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
def _training_statistics(cache, classes, config, tokens, iterations, seed, device, *, return_details=False, base_token_means=None):
    """Equal class weighting; EB noise uses images as sampling units."""
    token_means, image_means, image_variances = [], [], []
    for class_id in classes:
        indices = torch.nonzero(cache["labels"] == class_id, as_tuple=False).flatten()
        if base_token_means is None:
            centres, weights = _cluster(cache["patches"], indices, tokens, iterations,
                                        seed + class_id, device)
            mean, _ = weighted_token_moments(centres[None], weights)
            token_means.append(mean[0])
        else:
            token_means.append(base_token_means[class_id].detach().float().cpu())
        per_image = cache["patches"][indices].float().mean(dim=1)
        image_means.append(per_image.mean(dim=0))
        image_variances.append(per_image.var(dim=0, unbiased=False))
    base_mean = torch.stack(token_means).mean(dim=0)
    _, eb, details = empirical_bayes_channel_prior(torch.stack(image_means),
                                         torch.stack(image_variances), shots=config.shots, return_details=True)
    prior = eb if config.prior == "eb" else torch.ones_like(base_mean)
    if return_details:
        return base_mean, prior, details
    return base_mean, prior


@torch.no_grad()
def _prepare_episode(model, cache, episode, config,
                     num_tokens, iterations, seed, device, logit_scale, *, query_batch_size=128):
    """Only immutable, episode-local data. Fixed validation tasks reuse this."""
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
    query_indices = torch.cat(query_indices)
    targets = torch.arange(len(classes), device=device).repeat_interleave(config.query_shots)
    with torch.no_grad():
        # Bound query projection peak memory; per-image mapping is independent.
        outputs = [model.forward_features(cache["cls"][idx].to(device).float(),
                    cache["patches"][idx].to(device).float()) for idx in query_indices.split(query_batch_size)]
        output = {key: torch.cat([o[key] for o in outputs])
                  for key in ("global_features", "context_features")}
        raw_prototypes, _ = model.context.project_and_aggregate(raw, weights)
        # Frozen Global logits are shared by the objective and model selection.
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
    ref_stats = weighted_token_moments(torch.stack(reference).to(device),
                                        torch.stack(reference_weights).to(device))
    raw_stats = weighted_token_moments(raw[:config.way], weights[:config.way])
    raw_errors = moment_losses_from_stats(raw_stats, ref_stats, config.variance_eps, config.variance_mode)
    uncertainty = support_channel_variance(cache["patches"],
                                           [s["support"] for s in splits[:config.way]])
    return dict(raw=raw, weights=weights, ref_stats=ref_stats, raw_stats=raw_stats,
                support_variance=uncertainty.to(device),
                raw_errors=raw_errors, query=output["context_features"], targets=targets,
                global_scores=global_scores, raw_scores=raw_scores)


def _episode_objective(model, calibrator, cache, episode, config,
                       num_tokens, iterations, seed, device, logit_scale, *, prepared=None, query_batch_size=128):
    if prepared is None:
        prepared = _prepare_episode(model, cache, episode, config, num_tokens,
                                    iterations, seed, device, logit_scale, query_batch_size=query_batch_size)
    raw, weights = prepared["raw"], prepared["weights"]
    targets, global_scores, raw_scores = (prepared[k] for k in ("targets", "global_scores", "raw_scores"))
    support_var = prepared["support_variance"] if calibrator.base_within is not None else None
    calibrated = calibrator(raw[:config.way], support_var)
    candidates = torch.cat([calibrated, raw[config.way:]], dim=0)
    prototypes, _ = model.context.project_and_aggregate(candidates, weights)
    scores = prepared["query"] @ prototypes.t() * logit_scale
    fused = model.fusion(global_scores, scores)
    query_loss = F.cross_entropy(fused, targets)
    cal_stats = weighted_token_moments(calibrated, weights[:config.way])
    mean_loss, variance_loss = moment_losses_from_stats(cal_stats, prepared["ref_stats"],
                                                         config.variance_eps, config.variance_mode)
    prior_loss = calibrator.prior_loss() if config.prior != "none" else calibrated.new_zeros(())
    # Angular error has no implicit 1/D factor and matches cosine inference.
    # Weight log-variance matching by actual Reference centre dispersion.
    # Preserve the original unscaled errors as diagnostics for comparisons.
    ref_mean, ref_var = prepared["ref_stats"]
    direction = 0.5 * (F.normalize(cal_stats[0], dim=-1) -
                       F.normalize(ref_mean, dim=-1)).square().sum(-1).mean()
    dispersion = ref_var.sum(-1).mean().detach()
    weighted = dict(weighted_mean_loss=config.mean_weight * direction,
                    weighted_variance_loss=config.variance_weight * dispersion * variance_loss,
                    weighted_query_loss=config.query_weight * query_loss,
                    weighted_prior_loss=config.effective_prior_weight * prior_loss)
    loss = sum(weighted.values())
    with torch.no_grad():
        raw_mean, raw_var = prepared["raw_errors"]
        correct = scores.argmax(dim=-1) == targets
        novel = targets < config.way
        fused = fused.detach()
        raw_fused = model.fusion(global_scores, raw_scores)
        metrics = {
            "loss": loss.detach(), "mean_error": mean_loss.detach(),
            "log_variance_error": variance_loss.detach(),
            "raw_mean_error": raw_mean, "raw_log_variance_error": raw_var,
            "context_query_ce": F.cross_entropy(scores, targets),
            "fused_query_ce": query_loss.detach(),
            "raw_fused_query_ce": F.cross_entropy(raw_fused, targets),
            "new_fused_accuracy": (fused[novel].argmax(-1) == targets[novel]).float().mean(),
            "old_fused_accuracy": (fused[~novel].argmax(-1) == targets[~novel]).float().mean(),
            "direction_error": direction.detach(), "reference_dispersion": dispersion,
            "mean_support_gate": (calibrator.support_gate(support_var).mean() if support_var is not None
                                  else scores.new_ones(())),
            "raw_context_query_ce": F.cross_entropy(raw_scores, targets),
            "context_accuracy": correct.float().mean(),
            "new_context_accuracy": correct[novel].float().mean(),
            "old_context_accuracy": correct[~novel].float().mean(),
            "raw_context_accuracy": (raw_scores.argmax(-1) == targets).float().mean(),
            "fused_accuracy": (fused.argmax(-1) == targets).float().mean(),
            "raw_fused_accuracy": (raw_fused.argmax(-1) == targets).float().mean(),
        }
        for name, stats in (("raw_support", prepared["raw_stats"]),
                            ("calibrated_support", cal_stats), ("reference", prepared["ref_stats"])):
            var = stats[1]
            metrics[name + "_low_variance_ratio"] = (var <= config.variance_eps).float().mean()
            metrics[name + "_below_floor_ratio"] = (var < config.variance_eps).float().mean()
            metrics[name + "_variance_mean"] = var.mean()
        metrics.update({key: value.detach() for key, value in weighted.items()})
        metrics["prior_loss"] = prior_loss.detach()
        metrics.update(_parameter_metric_tensors(calibrator))
        metrics = _scalar_metrics(metrics)
    return loss, metrics


def _scalar_metrics(metrics):
    # One device-to-host synchronization instead of one per diagnostic scalar.
    values = torch.stack([v.detach().float() for v in metrics.values()]).cpu().tolist()
    return dict(zip(metrics, values))


@torch.no_grad()
def _parameter_metric_tensors(calibrator):
    scale, bias = calibrator.scale, calibrator.bias
    return {"scale_mean": scale.mean(), "scale_std": scale.std(unbiased=False),
            "scale_min": scale.min(), "scale_max": scale.max(),
            "scale_shrink_ratio": (scale < 1).float().mean(),
            "scale_expand_ratio": (scale > 1).float().mean(),
            "scale_identity_distance": (scale - 1).square().mean(),
            "bias_l2_norm": bias.norm(), "bias_abs_mean": bias.abs().mean(),
            "prior_scale_mse": (calibrator.log_scale_limit * torch.tanh(calibrator.raw_log_scale)
                                - calibrator.target_log_scale()).square().mean(),
            "prior_bias_mse": bias.square().mean()}


def _parameter_diagnostics(calibrator):
    return _scalar_metrics(_parameter_metric_tensors(calibrator))


def _prior_diagnostics(details, limit):
    raw = details["raw_prior"]
    quantiles = torch.quantile(raw.float(), raw.new_tensor([.05, .5, .95])).tolist()
    return {"eb_prior_mean": float(raw.mean()), "eb_prior_std": float(raw.std(unbiased=False)),
            "eb_prior_min": float(raw.min()), "eb_prior_max": float(raw.max()),
            **dict(zip(("eb_prior_q05", "eb_prior_q50", "eb_prior_q95"), quantiles)),
            "eb_prior_floor_ratio": float((raw < 1e-4).float().mean()),
            "eb_prior_scale_clip_ratio": float((raw.clamp(1e-4, 1.) < math.exp(-limit)).float().mean()),
            "between_variance_mean": float(details["between"].mean()),
            "within_variance_mean": float(details["within"].mean())}



def _move_prepared(prepared, device):
    return {key: (tuple(v.to(device) for v in value) if isinstance(value, tuple)
                  else value.to(device)) for key, value in prepared.items()}


def improves_over_identity(candidate, best, identity):
    """Rank fixed Base validation episodes only. Retain identity on CE ties."""
    return (candidate["fused_query_ce"] < best["fused_query_ce"] - 1e-8
            and candidate["fused_accuracy"] >= identity["fused_accuracy"] - 1e-7
            and candidate["new_fused_accuracy"] >= identity["new_fused_accuracy"] - 1e-7)


def fit_prototype_calibrator(model, cache, config, *, num_tokens=16, iterations=10,
                              seed=1, device="cpu", logit_scale=16.0, log=None, base_token_means=None,
                              query_batch_size=128):
    """Fit and select on the deployed scores using class-disjoint Base episodes.

    Identity is a selection candidate. Validation episodes repeat exactly at
    every selection step. The returned metadata contains no image features or
    per-image indices. All original VSMR trainability flags are restored.
    """
    config.validate(num_tokens)
    if query_batch_size < 1:
        raise ValueError("Calibration query batch size must be positive.")
    validate_patch_capacity(cache, config, num_tokens)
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
        mean, prior, details = _training_statistics(cache, train_classes, config, num_tokens,
                                           iterations, seed, device, return_details=True, base_token_means=base_token_means)
        prior_diagnostics = _prior_diagnostics(details, config.log_scale_limit)
        emit(dict(prior_diagnostics, stage="calibration_statistics", prior=config.prior))
        calibrator.set_base_statistics(mean, prior)
        calibrator.set_base_within(details["within"])
        optimizer = torch.optim.Adam(calibrator.parameters(), lr=config.lr)

        # Frozen mapping and fixed validation episodes: cluster/project once, not at every checkpoint.
        # Cache on CPU to bound GPU resident memory; discarded when fitting returns.
        started = time.perf_counter()
        generator = torch.Generator().manual_seed(seed + 1_000_003)
        prepared_validation = []
        for _ in range(config.validation_episodes):
            episode = sample_calibration_episode(cache["labels"], validation_classes, config, generator)
            prepared = _prepare_episode(model, cache, episode, config, num_tokens,
                                        iterations, seed, device, logit_scale, query_batch_size=query_batch_size)
            prepared_validation.append(_move_prepared(prepared, "cpu"))
        preparation_seconds = time.perf_counter() - started

        @torch.no_grad()
        def validate(step):
            totals = {}
            for prepared in prepared_validation:
                _, metrics = _episode_objective(model, calibrator, cache, None, config,
                                                num_tokens, iterations, seed, device, logit_scale,
                                                prepared=_move_prepared(prepared, device))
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
                                            num_tokens, iterations, seed, device, logit_scale,
                                            query_batch_size=query_batch_size)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite calibration objective.")
            loss.backward()
            for name, parameter in calibrator.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError("Missing/non-finite calibrator gradient: " + name)
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("Calibration must not update any VSMR parameter.")
            metrics.update(_scalar_metrics({"raw_log_scale_grad_norm": calibrator.raw_log_scale.grad.norm(),
                                            "bias_grad_norm": calibrator.bias.grad.norm()}))
            metrics["calibrator_grad_norm"] = math.hypot(metrics["raw_log_scale_grad_norm"], metrics["bias_grad_norm"])
            optimizer.step()
            emit(dict(metrics, stage="calibration_train", step=step, parameter_state="pre_optimizer_step"))
            if step % config.validate_every == 0 or step == config.episodes:
                metrics = validate(step)
                if improves_over_identity(metrics, best_metrics, baseline):
                    best_metrics, best_step = metrics, step
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in calibrator.state_dict().items()}
        calibrator.load_state_dict(best_state)
        calibrator.zero_grad(set_to_none=True)
        calibrator.requires_grad_(False).eval()
        metadata = {
            "version": 2, "config": asdict(config), "train_classes": train_classes,
            "validation_classes": validation_classes, "selected_step": best_step,
            "identity_validation": baseline, "selected_validation": best_metrics,
            "selection_metric": "fused_query_ce", "seed": int(seed),
            "selection_guard": "nondecreasing fused and pseudo-new accuracy vs identity",
            "support_conditioned": True,
            "num_tokens": int(num_tokens), "effective_prior_weight": config.effective_prior_weight,
            "variance_matching_degenerate": num_tokens == 1,
            "prior_diagnostics": prior_diagnostics,
            "parameter_diagnostics": _parameter_diagnostics(calibrator),
            "validation_preparation_seconds": preparation_seconds,
            "channels": {"between_variance": details["between"].cpu().tolist(),
                         "within_variance": details["within"].cpu().tolist(),
                         "eb_prior_raw": details["raw_prior"].cpu().tolist(),
                         "effective_prior_scale": calibrator.target_log_scale().exp().detach().cpu().tolist(),
                         "learned_scale": calibrator.scale.detach().cpu().tolist(),
                         "learned_bias": calibrator.bias.detach().cpu().tolist()},
        }
        return calibrator, metadata
    finally:
        for parameter, flag in zip(model.parameters(), flags):
            parameter.requires_grad_(flag)
        model.train(mode)
