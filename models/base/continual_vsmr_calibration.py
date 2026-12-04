"""BCMPC primitives used by the optional ContinualVSMR calibration stage.

Token variance describes dispersion of cluster centres, not total Patch or
image-level class variance. Empirical Bayes supplies an optional weak prior.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def weighted_token_moments(tokens, weights, eps=1e-8):
    """Return weighted mean/variance for unordered token sets.

    Args:
        tokens: Tensor [B,M,D].
        weights: Tensor [B,M] or [M], strictly positive.
    """
    if tokens.ndim != 3 or tokens.shape[1] < 1 or tokens.shape[2] < 1:
        raise ValueError("tokens must have non-empty shape [B,M,D].")
    if not torch.isfinite(tokens).all():
        raise ValueError("tokens contain non-finite values.")
    weights = torch.as_tensor(weights, device=tokens.device, dtype=tokens.dtype)
    if weights.ndim == 1:
        weights = weights.unsqueeze(0).expand(tokens.shape[0], -1)
    if weights.shape != tokens.shape[:2]:
        raise ValueError("weights must have shape [B,M] or [M].")
    if not torch.isfinite(weights).all() or torch.any(weights <= 0):
        raise ValueError("weights must be finite and strictly positive.")
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(eps)
    mean = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
    variance = torch.sum(
        weights.unsqueeze(-1) * (tokens - mean.unsqueeze(1)).square(),
        dim=1,
    )
    return mean, variance


def prototype_moment_losses(
    calibrated_support,
    support_weights,
    reference_tokens,
    reference_weights,
    eps=1e-5,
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
    mean_loss = F.mse_loss(support_mean, reference_mean)
    variance_loss = F.mse_loss(
        torch.log(support_var.clamp_min(eps)),
        torch.log(reference_var.clamp_min(eps)),
    )
    return mean_loss, variance_loss


def empirical_bayes_channel_prior(
    base_class_means,
    within_class_image_variances,
    shots=5,
    eps=1e-8,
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
    return mean.detach(), shrinkage.clamp(1e-4, 1.0).detach()


class ChannelWisePrototypeCalibrator(nn.Module):
    """Shared channel-wise affine calibration for class-level visual tokens.

    The same positive, bounded scale and bias are applied to every token of
    every novel class. Token order is irrelevant; class-specific parameters
    and sample-level replay are not introduced.
    """

    def __init__(self, embed_dim=768, log_scale_limit=1.5, eps=1e-6):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.log_scale_limit = float(log_scale_limit)
        self.eps = float(eps)
        if self.embed_dim < 1 or self.log_scale_limit <= 0 or self.eps <= 0:
            raise ValueError("embed_dim, log_scale_limit and eps must be positive.")
        self.raw_log_scale = nn.Parameter(torch.zeros(self.embed_dim))
        self.bias = nn.Parameter(torch.zeros(self.embed_dim))
        self.register_buffer("base_mean", torch.zeros(self.embed_dim))
        self.register_buffer("eb_prior", torch.ones(self.embed_dim))
        self.register_buffer("_statistics_ready", torch.tensor(False))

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

    def forward(self, tokens):
        if not bool(self._statistics_ready.item()):
            raise RuntimeError("Call set_base_statistics before calibration.")
        if tokens.ndim < 2 or tokens.shape[-1] != self.embed_dim:
            raise ValueError("Expected token tensor [...,M,D] with configured D.")
        if not torch.isfinite(tokens).all():
            raise ValueError("Prototype tokens contain non-finite values.")
        transformed = (
            self.base_mean
            + self.scale * (tokens - self.base_mean)
            + self.bias
        )
        return F.normalize(transformed, p=2, dim=-1, eps=self.eps)

    def prior_loss(self):
        """Weak, attainable EB target plus zero-centred bias regularization."""
        target_log_scale = self.eb_prior.clamp_min(self.eps).log().clamp(
            min=-self.log_scale_limit, max=0.0
        )
        return (
            torch.log(self.scale.clamp_min(self.eps))
            - target_log_scale
        ).square().mean() + self.bias.square().mean()
