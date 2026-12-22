"""Base-only fusion fit and support-only incremental objectives for Prompt V1.2."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def fit_fusion_weight(model, cache, classes, build_tokens, shots, seed, device, batch_size, scale):
    """Refit the existing scalar on class-balanced, disjoint Base support/query draws.

    These are in-sample Base representation data, not independent test metrics.
    The same procedure runs with or without the calibrator or Prompt updates.
    """
    if model.fusion.score_mode != "fused":
        return None
    labels = cache["labels"]
    groups = [torch.where(labels == c)[0] for c in classes]
    query_count = min(15, min(map(len, groups)) - shots)
    if query_count < 1:
        return {"stage": "fusion_fit", "skipped": "no disjoint Base queries"}
    generator = torch.Generator().manual_seed(seed + 3000017)
    scores = []
    for _ in range(3):
        draw = torch.stack([g[torch.randperm(len(g), generator=generator)[:shots + query_count]]
                            for g in groups])
        support = draw[:, :shots].flatten()
        queries = draw[:, shots:].flatten()
        # Gather the selected images only. No full-cache device transfer.
        memory = build_tokens(cache["patches"][support], labels[support], classes)
        tokens, weights, ids = memory.tensors(device)
        if ids.tolist() != classes:
            raise RuntimeError("Invalid fusion episode class order.")
        ctx, _ = model.context.project_and_aggregate(tokens, weights)
        features = model.context.global_features(cache["cls"][support].to(device).float())
        glob = F.normalize(features.reshape(len(classes), shots, -1).mean(1), dim=-1)
        for idx in queries.split(batch_size):
            output = model.forward_features(cache["cls"][idx].to(device).float(),
                                            cache["patches"][idx].to(device).float())
            scores.append((output["global_features"] @ glob.t() * scale,
                           output["context_features"] @ ctx.t() * scale,
                           labels[idx].to(device)))
    g, c, y = (torch.cat(items) for items in zip(*scores))
    initial = model.fusion.alpha.detach()
    # Include the original fit. Keep both branches available in fused mode.
    grid = torch.cat([initial.reshape(1), torch.arange(1, 20, device=device) / 20])
    stats = []
    for a in grid:
        logits = a * g + (1 - a) * c
        stats.append(torch.stack([(logits.argmax(1) == y).float().mean(),
                                  F.cross_entropy(logits, y)]))
    stats = torch.stack(stats)
    if not torch.isfinite(stats).all():
        raise FloatingPointError("Non-finite fusion fit.")
    # Top-1 is the reported metric. Use CE to break equal-accuracy ties.
    best = stats[:, 1].masked_fill(stats[:, 0] < stats[:, 0].max(), float("inf")).argmin()
    model.fusion.logit_alpha.copy_(torch.logit(grid[best]))
    return {"stage": "fusion_fit", "source": "base_train_only", "shots": shots,
            "query_count": len(y), "alpha_before": float(initial),
            "alpha_after": float(model.fusion.alpha), "accuracy_before": float(stats[0, 0]),
            "accuracy_after": float(stats[best, 0]), "ce_after": float(stats[best, 1])}


def support_loo_scores(features, targets, old_count, prototypes, scale):
    """Use the other K-1 images for each positive. Historical candidates stay fixed.

    Construct the new-class bank from support image representations only.
    This auxiliary objective never modifies the persistent prototype memory.
    """
    count = prototypes.shape[0] - old_count
    labels = targets - old_count
    hot = F.one_hot(labels, count).to(features.dtype)
    sums = hot.t() @ features
    positives = F.normalize(sums[labels] - features, dim=-1)
    new_scores = features @ F.normalize(sums, dim=-1).t()
    new_scores = new_scores.scatter(1, labels[:, None], (features * positives).sum(1, keepdim=True))
    return torch.cat([features @ prototypes[:old_count].t(), new_scores], dim=1) * scale


def history_penalties(current, birth, relations, reference):
    """Smoothed RMS drift avoids cancellation of 1-cos for nearby FP32 vectors."""
    def rms(values):
        # Smooth the origin so the gradient vanishes at an exact match.
        return (values.square().mean() + 1e-8).sqrt() - 1e-4

    delta = F.normalize(current.float(), dim=-1) - F.normalize(birth.detach().float(), dim=-1)
    position = rms(delta.norm(dim=-1))
    if len(current) < 2:
        return position, relations.sum() * 0
    i, j = torch.triu_indices(len(current), len(current), offset=1, device=current.device)
    return position, rms(relations[i, j] - reference.detach()[i, j])
