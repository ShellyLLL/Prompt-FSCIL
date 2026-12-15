"""Class-level prototype memory and mathematically explicit VSMR utilities.

No sample-level replay memory, LOO estimator, or per-sample historical anchor
is defined in this module. Persistent memory is one weighted set of visual
prototype tokens per class.
"""
import torch
import torch.nn.functional as F


class ClassPrototypeMemory:
    """CPU FP16 memory containing M visual tokens and weights per class."""

    def __init__(self, num_tokens=16):
        self.num_tokens = int(num_tokens)
        if self.num_tokens < 1:
            raise ValueError("num_tokens must be positive.")
        self._class_ids = []
        self._features = []
        self._weights = []
        self.feature_dim = None

    @property
    def class_ids(self):
        return list(self._class_ids)

    def class_ids_tensor(self, device=None):
        return torch.tensor(self._class_ids, dtype=torch.long, device=device)

    def add_class(self, class_id, features, weights):
        class_id = int(class_id)
        features = torch.as_tensor(features).detach().float().cpu()
        weights = torch.as_tensor(weights).detach().float().cpu().reshape(-1)
        if class_id in self._class_ids:
            raise RuntimeError("Class prototype memory already contains class {}.".format(class_id))
        if self._class_ids and class_id <= self._class_ids[-1]:
            raise ValueError("Classes must be appended in strictly increasing ID order.")
        if features.ndim != 2 or features.shape[0] != self.num_tokens:
            raise ValueError(
                "Expected class tokens [{},D], got {}.".format(
                    self.num_tokens, tuple(features.shape)
                )
            )
        if weights.shape != (self.num_tokens,):
            raise ValueError("Prototype weights must have shape [num_tokens].")
        if not torch.isfinite(features).all() or not torch.isfinite(weights).all():
            raise ValueError("Prototype memory cannot contain non-finite values.")
        if torch.any(weights <= 0):
            raise ValueError("Every prototype token must have a strictly positive weight.")
        if self.feature_dim is None:
            self.feature_dim = int(features.shape[-1])
        elif int(features.shape[-1]) != self.feature_dim:
            raise ValueError("All class prototype tokens must share the same feature dimension.")
        features = F.normalize(features, dim=-1)
        weights = weights / weights.sum().clamp_min(1e-12)
        self._class_ids.append(class_id)
        self._features.append(features.half().contiguous())
        self._weights.append(weights.half().contiguous())

    def tensors(self, device, dtype=torch.float32):
        if not self._class_ids:
            raise RuntimeError("Class prototype memory is empty.")
        features = torch.stack(self._features).to(device=device, dtype=dtype)
        weights = torch.stack(self._weights).to(device=device, dtype=dtype)
        classes = self.class_ids_tensor(device=device)
        return features, weights, classes

    def state_dict(self):
        if not self._class_ids:
            features = torch.empty((0, self.num_tokens, self.feature_dim or 0), dtype=torch.float16)
            weights = torch.empty((0, self.num_tokens), dtype=torch.float16)
        else:
            features = torch.stack(self._features).clone()
            weights = torch.stack(self._weights).clone()
        return {
            "num_tokens": self.num_tokens,
            "class_ids": list(self._class_ids),
            "features": features,
            "weights": weights,
        }

    def load_state_dict(self, state):
        if int(state["num_tokens"]) != self.num_tokens:
            raise ValueError("Checkpoint prototype-token count {} does not match configured M={}.".format(state["num_tokens"], self.num_tokens))
        class_ids = [int(value) for value in state["class_ids"]]
        features = torch.as_tensor(state["features"]).detach().cpu()
        weights = torch.as_tensor(state["weights"]).detach().cpu()
        if (features.ndim != 3 or features.shape[:2] != (len(class_ids), self.num_tokens)
                or (class_ids and features.shape[-1] < 1)):
            raise ValueError("Malformed class prototype feature memory in checkpoint.")
        if weights.shape != (len(class_ids), self.num_tokens):
            raise ValueError("Malformed class prototype weights in checkpoint.")
        if class_ids != sorted(set(class_ids)):
            raise ValueError("Checkpoint class IDs must be unique and increasing.")
        if features.dtype != torch.float16 or weights.dtype != torch.float16:
            raise ValueError("Checkpoint class memory must use FP16 storage.")
        if not torch.isfinite(features).all() or not torch.isfinite(weights).all() or torch.any(weights <= 0):
            raise ValueError("Checkpoint class memory contains invalid values.")
        if class_ids:
            norms = features.float().norm(dim=-1)
            if not torch.all((norms == 0) | ((norms - 1).abs() <= 2e-3)):
                raise ValueError("Checkpoint class tokens must be normalized (or zero).")
            if not torch.allclose(weights.float().sum(-1), torch.ones(len(class_ids)), atol=2e-3, rtol=0):
                raise ValueError("Checkpoint weights must sum to one.")
        # Do not normalize/quantize existing historical tokens a second time.
        self._class_ids = class_ids
        self._features = [row.clone().contiguous() for row in features]
        self._weights = [row.clone().contiguous() for row in weights]
        self.feature_dim = int(features.shape[-1]) or None

    def memory_bytes(self):
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in self._features + self._weights
        )

    def __len__(self):
        return len(self._class_ids)


def spherical_kmeans(features, num_clusters=16, iterations=10, seed=0, device="cpu"):
    """Deterministic spherical K-means with non-empty cluster repair.

    Args:
        features: [N,D] frozen Patch features.
        num_clusters: number of class-level memory tokens M.
        iterations: Lloyd iterations.
        seed: deterministic first-centre offset.

    Returns:
        centres [M,D] and positive empirical cluster weights [M], both on CPU.
    """
    features = torch.as_tensor(features).detach().to(device=device, dtype=torch.float32)
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Spherical K-means expects a non-empty [N,D] tensor.")
    if not torch.isfinite(features).all():
        raise ValueError("Spherical K-means input contains non-finite values.")
    n, dim = features.shape
    num_clusters = int(num_clusters)
    iterations = int(iterations)
    if num_clusters < 1 or n < num_clusters:
        raise ValueError("K-means requires 1 <= num_clusters <= number of Patch tokens.")
    if iterations < 1:
        raise ValueError("K-means iterations must be positive.")

    x = F.normalize(features, dim=-1)
    selected = [int(seed) % n]
    nearest_similarity = x @ x[selected[0]]
    while len(selected) < num_clusters:
        candidate_scores = nearest_similarity.clone()
        candidate_scores[torch.tensor(selected, dtype=torch.long, device=x.device)] = float("inf")
        index = int(torch.argmin(candidate_scores))
        selected.append(index)
        nearest_similarity = torch.maximum(nearest_similarity, x @ x[index])
    centres = x[torch.tensor(selected, dtype=torch.long, device=x.device)].clone()

    def assign_and_repair(current_centres):
        similarities = x @ current_centres.t()
        assignments = similarities.argmax(dim=1)
        counts = torch.bincount(assignments, minlength=num_clusters)
        for empty_cluster in torch.nonzero(counts == 0, as_tuple=False).flatten().tolist():
            assigned_similarity = similarities.gather(
                1, assignments.unsqueeze(1)
            ).squeeze(1)
            eligible = counts[assignments] > 1
            assigned_similarity = assigned_similarity.masked_fill(
                ~eligible, float("inf")
            )
            point_index = int(torch.argmin(assigned_similarity))
            donor = int(assignments[point_index])
            assignments[point_index] = int(empty_cluster)
            counts[donor] -= 1
            counts[empty_cluster] += 1
        return similarities, assignments, counts

    for _ in range(iterations):
        _, assignments, counts = assign_and_repair(centres)
        sums = torch.zeros((num_clusters, dim), dtype=x.dtype, device=x.device)
        sums.index_add_(0, assignments, x)
        norms = sums.norm(dim=-1, keepdim=True)
        updated = torch.where(
            norms > 1e-8,
            sums / norms.clamp_min(1e-8),
            centres,
        )
        converged = torch.max(1.0 - (updated * centres).sum(-1)) < 1e-6
        centres = updated
        if bool(converged):
            break

    _, assignments, counts = assign_and_repair(centres)
    sums = torch.zeros((num_clusters, dim), dtype=x.dtype, device=x.device)
    sums.index_add_(0, assignments, x)
    norms = sums.norm(dim=-1, keepdim=True)
    centres = torch.where(norms > 1e-8, sums / norms.clamp_min(1e-8), centres)
    counts = torch.bincount(assignments, minlength=num_clusters)
    if torch.any(counts == 0):
        raise RuntimeError("Spherical K-means failed to produce non-empty clusters.")
    weights = counts.to(torch.float32) / float(n)
    return centres.detach().cpu().contiguous(), weights.detach().cpu().contiguous()


def normalized_class_means(features, labels, classes=None):
    """Normalized means of already projected, per-sample features."""
    if features.ndim != 2 or labels.ndim != 1 or features.shape[0] != labels.numel():
        raise ValueError("Expected features [N,D] and labels [N].")
    classes = (
        torch.unique(labels, sorted=True)
        if classes is None
        else torch.as_tensor(classes, dtype=torch.long, device=labels.device).reshape(-1)
    )
    if classes.numel() == 0 or torch.unique(classes).numel() != classes.numel():
        raise ValueError("Prototype classes must be non-empty and unique.")
    prototypes = []
    for class_id in classes.tolist():
        selected = features[labels == int(class_id)]
        if selected.shape[0] == 0:
            raise ValueError("Class {} has no feature samples.".format(class_id))
        prototypes.append(F.normalize(selected.float().mean(0), dim=-1))
    return classes, torch.stack(prototypes)


def pairwise_cosine_matrix(prototypes):
    """Cosine relation matrix for a fixed, ordered class-prototype bank."""
    if prototypes.ndim != 2 or prototypes.shape[0] == 0:
        raise ValueError("Expected a non-empty prototype matrix [C,D].")
    normalized = F.normalize(prototypes.float(), dim=-1)
    return normalized @ normalized.t()


def prototype_position_loss(current, birth_reference):
    """Preserve historical class-prototype directions from class introduction."""
    if current.ndim != 2 or current.shape != birth_reference.shape or current.shape[0] == 0:
        raise ValueError("Current and Birth prototypes must share non-empty [C,D] shapes.")
    current = F.normalize(current.float(), dim=-1)
    reference = F.normalize(birth_reference.detach().float(), dim=-1)
    return (1.0 - (current * reference).sum(-1)).mean()


def prototype_relation_loss(current_relations, reference_relations):
    """Preserve upper-triangular pairwise cosine relations from prior Session."""
    if (
        current_relations.ndim != 2
        or current_relations.shape[0] != current_relations.shape[1]
        or current_relations.shape != reference_relations.shape
    ):
        raise ValueError("Current and reference relation matrices must be equal square matrices.")
    count = current_relations.shape[0]
    if count < 2:
        return current_relations.sum() * 0.0
    mask = torch.triu(
        torch.ones((count, count), dtype=torch.bool, device=current_relations.device),
        diagonal=1,
    )
    return F.mse_loss(
        current_relations[mask],
        reference_relations.detach().to(
            device=current_relations.device, dtype=current_relations.dtype
        )[mask],
    )
