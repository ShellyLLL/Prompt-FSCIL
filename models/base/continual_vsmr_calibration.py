"""BCMPC primitives used by the optional ContinualVSMR calibration stage.

Token variance describes dispersion of cluster centres, not total Patch or
image-level class variance. Empirical Bayes supplies an optional weak prior.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def weighted_token_moments(tokens, weights, eps=1e-8):
    """Return weighted mean/variance for unordered token sets.

    Args:
        tokens: Tensor [B,M,D].
        weights: Tensor [B,M] or [M], strictly positive.
        eps: retained for API compatibility. Positive weights are normalized
            by their actual sum, not a floor-biased denominator.
    """
    if tokens.ndim != 3 or tokens.shape[1] < 1 or tokens.shape[2] < 1:
        raise ValueError("tokens must have non-empty shape [B,M,D].")
    if not torch.isfinite(tokens).all():
        raise ValueError("tokens contain non-finite values.")
    tokens = tokens.float()
    weights = torch.as_tensor(weights, device=tokens.device, dtype=torch.float32)
    if weights.ndim == 1:
        weights = weights.unsqueeze(0).expand(tokens.shape[0], -1)
    if weights.shape != tokens.shape[:2]:
        raise ValueError("weights must have shape [B,M] or [M].")
    if not torch.isfinite(weights).all() or torch.any(weights <= 0):
        raise ValueError("weights must be finite and strictly positive.")
    weights = weights / weights.sum(dim=1, keepdim=True)
    mean = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
    variance = torch.sum(
        weights.unsqueeze(-1) * (tokens - mean.unsqueeze(1)).square(),
        dim=1,
    )
    return mean, variance


def stabilized_log_variance(variance, eps=1e-5, mode="additive", *, _trusted=False):
    """Stable FP32 log variance; additive keeps gradients below the floor.

    Internal weighted squared deviations are non-negative by construction.
    Skip redundant device synchronizations for those already validated inputs.
    """
    if not math.isfinite(eps) or eps < torch.finfo(torch.float32).tiny or eps > torch.finfo(torch.float32).max:
        raise ValueError("Variance epsilon must be finite, positive and representable in FP32.")
    variance = variance.float()
    if not _trusted and (not torch.isfinite(variance).all() or torch.any(variance < 0)):
        raise ValueError("Variance must be finite and non-negative.")
    if mode == "additive":
        return torch.log(variance + eps)
    if mode == "clamp":
        return torch.log(variance.clamp_min(eps))
    raise ValueError("Unsupported variance mode: " + str(mode))


def moment_losses_from_stats(support, reference, eps=1e-5, variance_mode="additive"):
    return (F.mse_loss(support[0], reference[0]),
            F.mse_loss(stabilized_log_variance(support[1], eps, variance_mode, _trusted=True),
                       stabilized_log_variance(reference[1], eps, variance_mode, _trusted=True)))


def prototype_moment_losses(
    calibrated_support,
    support_weights,
    reference_tokens,
    reference_weights,
    eps=1e-5,
    variance_mode="additive",
):
    """Permutation-invariant weighted mean and log-variance matching losses."""
    if calibrated_support.ndim != 3 or reference_tokens.ndim != 3:
        raise ValueError("Support and Reference tokens must have shape [B,M,D].")
    if calibrated_support.shape[0] != reference_tokens.shape[0]:
        raise ValueError("Support and Reference batch sizes must match.")
    if calibrated_support.shape[-1] != reference_tokens.shape[-1]:
        raise ValueError("Support and Reference feature dimensions must match.")
    support_mean, support_var = weighted_token_moments(
        calibrated_support, support_weights
    )
    reference_mean, reference_var = weighted_token_moments(
        reference_tokens, reference_weights
    )
    return moment_losses_from_stats((support_mean, support_var),
                                    (reference_mean, reference_var), eps, variance_mode)


def empirical_bayes_channel_prior(
    base_class_means,
    within_class_image_variances,
    shots=5,
    eps=1e-8,
    *, return_details=False,
):
    """Estimate a diagonal Gaussian shrinkage prior from base-class statistics.

    base_class_means: [C,D], one equally weighted mean per base class.
    within_class_image_variances: [C,D], variance of per-image feature means
        within each class (images, not individual Patch tokens, are the
        sampling units).
    """
    if base_class_means.ndim != 2 or base_class_means.shape[0] < 2:
        raise ValueError("base_class_means must have shape [C,D] with C >= 2.")
    if within_class_image_variances.shape != base_class_means.shape:
        raise ValueError("Within-class variances must match [C,D] class means.")
    if int(shots) < 1:
        raise ValueError("shots must be positive.")
    if (
        not torch.isfinite(base_class_means).all()
        or not torch.isfinite(within_class_image_variances).all()
        or torch.any(within_class_image_variances < 0)
    ):
        raise ValueError("Base statistics must be finite and variances non-negative.")

    base_class_means = base_class_means.float()
    within_class_image_variances = within_class_image_variances.float()
    mean = base_class_means.mean(dim=0)
    between = base_class_means.var(dim=0, unbiased=False)
    within = within_class_image_variances.mean(dim=0)
    shrinkage = between / (between + within / float(shots) + eps)
    result = (mean.detach(), shrinkage.clamp(1e-4, 1.0).detach())
    if return_details:
        return (*result, {"between": between.detach(), "within": within.detach(),
                          "raw_prior": shrinkage.detach()})
    return result


def support_channel_variance(patches, groups):
    """One observation per Support image. Never include Reference/Query images."""
    return torch.stack([patches[idx].float().mean(1).var(0, unbiased=False) for idx in groups])


class ChannelWisePrototypeCalibrator(nn.Module):
    """Shared channel-wise affine calibration for class-level visual tokens.

    Support uncertainty modulates the shared affine residual per class and
    channel. All centres of a class use the same gate. No learned class-specific
    parameters or historical image features are needed.
    """

    def __init__(self, embed_dim=768, log_scale_limit=1.5, eps=1e-6):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.log_scale_limit = float(log_scale_limit)
        self.eps = float(eps)
        if (self.embed_dim < 1 or not math.isfinite(self.log_scale_limit)
                or not 0 < self.log_scale_limit < 80 or not math.isfinite(self.eps) or self.eps <= 0):
            raise ValueError("embed_dim, log_scale_limit and eps must be positive.")
        self.raw_log_scale = nn.Parameter(torch.zeros(self.embed_dim))
        self.bias = nn.Parameter(torch.zeros(self.embed_dim))
        self.register_buffer("base_mean", torch.zeros(self.embed_dim))
        self.register_buffer("eb_prior", torch.ones(self.embed_dim))
        self.register_buffer("_statistics_ready", torch.tensor(False))
        # Reconstructed from existing aggregated channel statistics on restore.
        self.register_buffer("base_within", None, persistent=False)

    @property
    def scale(self):
        # Positive and bounded: exp(-limit) <= scale <= exp(limit).
        return torch.exp(
            self.log_scale_limit * torch.tanh(self.raw_log_scale)
        )

    def set_base_statistics(self, base_mean, eb_prior=None):
        base_mean = torch.as_tensor(
            base_mean, device=self.base_mean.device, dtype=self.base_mean.dtype
        ).reshape(-1)
        if base_mean.shape != (self.embed_dim,) or not torch.isfinite(base_mean).all():
            raise ValueError("base_mean must be a finite [D] vector.")
        if eb_prior is None:
            eb_prior = torch.ones_like(base_mean)
        else:
            eb_prior = torch.as_tensor(
                eb_prior, device=self.eb_prior.device, dtype=self.eb_prior.dtype
            ).reshape(-1)
        if (
            eb_prior.shape != (self.embed_dim,)
            or not torch.isfinite(eb_prior).all()
            or torch.any(eb_prior <= 0)
            or torch.any(eb_prior > 1.0)
        ):
            raise ValueError("eb_prior must be a finite [D] vector in (0,1].")
        self.base_mean.copy_(base_mean)
        self.eb_prior.copy_(eb_prior)
        self._statistics_ready.fill_(True)

    def set_base_within(self, variance):
        variance = torch.as_tensor(variance, device=self.base_mean.device, dtype=torch.float32)
        if (variance.shape != self.base_mean.shape or not torch.isfinite(variance).all()
                or (variance < 0).any()):
            raise ValueError("Invalid Base channel variance.")
        self.base_within = variance.detach().clone()

    def support_gate(self, variance):
        if self.base_within is None:
            raise RuntimeError("Missing Base channel variance.")
        variance = variance.to(self.base_within)
        if (variance.ndim != 2 or variance.shape[-1] != self.embed_dim
                or not torch.isfinite(variance).all() or (variance < 0).any()):
            raise ValueError("Invalid Support channel variance.")
        # A noisy channel relative to Base permits a larger correction.
        return variance / (variance + self.base_within + 1e-8)

    def forward(self, tokens, support_variance=None):
        if not bool(self._statistics_ready.item()):
            raise RuntimeError("Call set_base_statistics before calibration.")
        if tokens.ndim < 2 or tokens.shape[-1] != self.embed_dim:
            raise ValueError("Expected token tensor [...,M,D] with configured D.")
        if not torch.isfinite(tokens).all():
            raise ValueError("Prototype tokens contain non-finite values.")
        if support_variance is None:
            # Legacy shared-affine checkpoints and standalone primitive.
            transformed = self.base_mean + self.scale * (tokens - self.base_mean) + self.bias
        else:
            if tokens.ndim != 3 or tokens.shape[0] != len(support_variance):
                raise ValueError("Expected one Support variance vector per class.")
            gate = self.support_gate(support_variance)[:, None, :]
            residual = (self.scale - 1) * (tokens - self.base_mean) + self.bias
            transformed = tokens + gate * residual
        return F.normalize(transformed, p=2, dim=-1, eps=self.eps)

    def target_log_scale(self):
        return self.eb_prior.clamp_min(self.eps).log().clamp(
            min=-self.log_scale_limit, max=0.0)

    def prior_loss(self):
        """Weak, attainable EB target plus zero-centred bias regularization."""
        target_log_scale = self.target_log_scale()
        return (
            self.log_scale_limit * torch.tanh(self.raw_log_scale)
            - target_log_scale
        ).square().mean() + self.bias.square().mean()
