import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

# Contrastive loss for metric learning on instance prototypes, with cross-view consistency.
@dataclass
class MetricContrastiveLossCfg:
    ignore_label: int = 0
    # Kept separate from ignore_label for backward compatibility with existing
    # configs that override the background ID.  By default both 0 and -1 are
    # ignored by the metric instance loss.
    ignore_labels: tuple[int, ...] = (-1,)
    weight: float = 1.0
    margin: float = 1.0      # M
    lambda_pull: float = 2.0 # coeff for same instance
    lambda_push: float = 1.0 # coeff for diff instance
    lambda_cross_view: float = 2.0 # coeff for cross-view consistency
    delta_pull: float = 0.25
    delta_push: float = 1.0
    delta_cross_view: float = 0.5
    min_instance_pixels: int = 50
    # Disabled at 1.0.  Values >1 make semantically similar, different-instance
    # prototype pairs stronger push-loss negatives.
    semantic_hard_negative_weight: float = 1.0
    semantic_similarity_threshold: float = 0.5
    detach_semantic_features: bool = True

class MetricInstancePrototypeContrastiveLoss(nn.Module):
    def __init__(self, cfg: MetricContrastiveLossCfg):
        super().__init__()
        self.cfg = cfg

        if self.cfg.semantic_hard_negative_weight < 1.0:
            raise ValueError("semantic_hard_negative_weight must be >= 1.0")
        if not -1.0 <= self.cfg.semantic_similarity_threshold < 1.0:
            raise ValueError("semantic_similarity_threshold must be in [-1, 1)")

    def forward(
        self,
        feature_map: torch.Tensor,
        instance_mask: torch.Tensor,
        distill_infos=None,
        semantic_features: torch.Tensor | None = None,
    ):
        if feature_map is None or instance_mask is None:
            device = feature_map.device if feature_map is not None else (instance_mask.device if instance_mask is not None else 'cpu')
            zero_tensor = torch.tensor(0.0, device=device)
            return (
                zero_tensor,
                zero_tensor.clone().detach(),
                zero_tensor.clone().detach(),
                zero_tensor.clone().detach(),
            )

        b, v, c, _, _ = feature_map.shape
        device = feature_map.device
        zero = feature_map.sum() * 0.0

        delta_pull = self.cfg.delta_pull
        delta_push = self.cfg.delta_push
        delta_cross_view = self.cfg.delta_cross_view
        min_instance_pixels = max(1, int(self.cfg.min_instance_pixels))

        if semantic_features is None and distill_infos is not None:
            semantic_features = distill_infos.get("semantic_features")

        use_semantic_hard_negatives = (
            semantic_features is not None
            and self.cfg.semantic_hard_negative_weight > 1.0
        )
        if use_semantic_hard_negatives:
            if semantic_features.ndim != 5:
                raise ValueError(
                    "semantic_features must have shape (B,V,C,H,W), got "
                    f"{tuple(semantic_features.shape)}"
                )
            if semantic_features.shape[:2] != feature_map.shape[:2]:
                raise ValueError(
                    "semantic_features batch/view dimensions must match feature_map"
                )
            if semantic_features.shape[-2:] != feature_map.shape[-2:]:
                sem_b, sem_v, sem_c = semantic_features.shape[:3]
                semantic_features = F.interpolate(
                    semantic_features.reshape(
                        sem_b * sem_v, sem_c, *semantic_features.shape[-2:]
                    ),
                    size=feature_map.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).reshape(sem_b, sem_v, sem_c, *feature_map.shape[-2:])
            if self.cfg.detach_semantic_features:
                semantic_features = semantic_features.detach()

        ignore_labels = {self.cfg.ignore_label, *self.cfg.ignore_labels}

        # Normalize embedding vectors before distance computation.
        norm_feature_map = F.normalize(feature_map, p=2, dim=2)

        total_intra_pull = zero
        total_intra_push = zero
        total_cross_view_pull = zero
        intra_pull_count = 0
        intra_push_count = 0
        cross_view_count = 0

        for b_idx in range(b):
            # instance_id -> [mean_feat_from_view0, mean_feat_from_view1, ...]
            per_instance_view_means = {}

            for v_idx in range(v):
                feat_view = norm_feature_map[b_idx, v_idx].permute(1, 2, 0).reshape(-1, c)
                mask_view = instance_mask[b_idx, v_idx].reshape(-1)

                valid_mask = torch.ones_like(mask_view, dtype=torch.bool)
                for ignore_label in ignore_labels:
                    valid_mask = valid_mask & (mask_view != ignore_label)
                if not valid_mask.any():
                    continue
                
                if distill_infos is not None:
                    conf_mask = distill_infos['conf_mask'][b_idx, v_idx].reshape(-1).bool()
                    valid_mask = valid_mask & conf_mask

                feat_view = feat_view[valid_mask]
                mask_view = mask_view[valid_mask]
                semantic_view = None
                if use_semantic_hard_negatives:
                    semantic_view = semantic_features[b_idx, v_idx]
                    semantic_view = semantic_view.permute(1, 2, 0).reshape(
                        -1, semantic_view.shape[0]
                    )
                    semantic_view = semantic_view[valid_mask]

                instance_ids = torch.unique(mask_view, sorted=True)
                if instance_ids.numel() == 0:
                    continue

                view_pull = zero
                view_pull_count = 0
                view_instance_means = []
                view_semantic_means = []

                for inst_id in instance_ids:
                    inst_mask = mask_view == inst_id
                    if int(inst_mask.sum().item()) < min_instance_pixels:
                        continue

                    pixel_feats = feat_view[inst_mask]
                    if pixel_feats.numel() == 0:
                        continue

                    mean_feat = pixel_feats.mean(dim=0, keepdim=True)
                    # mean_feat = F.normalize(mean_feat, dim=1)

                    # Intra-view pull: pixels in the same instance should stay close.
                    pixel_dists = torch.linalg.norm(pixel_feats - mean_feat, dim=1)
                    view_pull = view_pull + F.relu(pixel_dists - delta_pull).mean()
                    view_pull_count += 1

                    mean_feat = mean_feat.squeeze(0)
                    view_instance_means.append(mean_feat)

                    if semantic_view is not None:
                        mean_semantic = semantic_view[inst_mask].float().mean(dim=0)
                        mean_semantic = F.normalize(
                            mean_semantic, p=2, dim=0, eps=1e-8
                        )
                        view_semantic_means.append(mean_semantic)

                    inst_key = int(inst_id.item())
                    if inst_key not in per_instance_view_means:
                        per_instance_view_means[inst_key] = []
                    per_instance_view_means[inst_key].append(mean_feat)

                if view_pull_count > 0:
                    total_intra_pull = total_intra_pull + view_pull / view_pull_count
                    intra_pull_count += 1

                # Intra-view push: different instances in the same view should separate.
                if len(view_instance_means) > 1:
                    means = torch.stack(view_instance_means, dim=0)
                    dist_mat = torch.cdist(means, means, p=2)
                    eye = torch.eye(means.shape[0], device=device, dtype=torch.bool)
                    push_values = F.relu(delta_push - dist_mat[~eye])
                    if len(view_semantic_means) == len(view_instance_means):
                        semantic_means = torch.stack(view_semantic_means, dim=0)
                        semantic_similarity = semantic_means @ semantic_means.mT
                        threshold = self.cfg.semantic_similarity_threshold
                        affinity = (
                            (semantic_similarity - threshold) / (1.0 - threshold)
                        ).clamp(0.0, 1.0)
                        pair_weights = 1.0 + (
                            self.cfg.semantic_hard_negative_weight - 1.0
                        ) * affinity[~eye]
                        # Keep the original pair-count denominator so a hard
                        # negative weight >1 genuinely increases its gradient,
                        # instead of merely redistributing a normalized mean.
                        push_loss = (push_values * pair_weights).mean()
                    else:
                        push_loss = push_values.mean()
                    total_intra_push = total_intra_push + push_loss
                    intra_push_count += 1

            # Cross-view pull: the same instance across different views should stay close.
            for view_means in per_instance_view_means.values():
                if len(view_means) < 2:
                    continue
                means = torch.stack(view_means, dim=0)
                dist_mat = torch.cdist(means, means, p=2)
                eye = torch.eye(means.shape[0], device=device, dtype=torch.bool)
                total_cross_view_pull = total_cross_view_pull + F.relu(dist_mat[~eye] - delta_cross_view).mean()
                cross_view_count += 1

        avg_intra_pull = total_intra_pull / intra_pull_count if intra_pull_count > 0 else zero
        avg_intra_push = total_intra_push / intra_push_count if intra_push_count > 0 else zero
        avg_cross_view_pull = total_cross_view_pull / cross_view_count if cross_view_count > 0 else zero

        avg_pull_loss = avg_intra_pull 
        avg_push_loss = avg_intra_push

        final_loss = (
            self.cfg.lambda_pull * avg_pull_loss +
            self.cfg.lambda_push * avg_push_loss +
            self.cfg.lambda_cross_view * avg_cross_view_pull
        ) * self.cfg.weight
        final_loss = torch.nan_to_num(final_loss, nan=0.0, posinf=0.0, neginf=0.0)
        return final_loss, avg_pull_loss.detach(), avg_push_loss.detach(), avg_cross_view_pull.detach()



class iggtcontrastive_loss(nn.Module):  
    def __init__(self, delta_pull=0.25, delta_push=1.0, weight_pull=2.0, weight_push=1.0):
        super().__init__()
        self.delta_pull = delta_pull
        self.delta_push = delta_push
        self.weight_pull = weight_pull
        self.weight_push = weight_push
    def multi_view_embedmask_contrastive_loss(
        self,
        features, instances,
        delta_pull=0.25, delta_push=1.0,
        delta_consistency=0.5, min_mask_pixels=50,
        weight_pull=2.0, weight_push=1.0, weight_consistency=2.0
    ):
        """
        Multi-view contrastive loss that ensures consistency across different views.

        Args:
            features: (B, N, C, H, W) tensor of pixel embeddings where N is number of views
            instances: list of length B, each element is (N, H, W, C_mask), C_mask is number of masks in that view
            delta_pull: margin for pull loss
            delta_push: margin for push loss  
            delta_consistency: margin for cross-view consistency loss
            min_mask_pixels: minimum number of pixels for a mask to be considered
            weight_pull: weight for pull loss
            weight_push: weight for push loss
            weight_consistency: weight for consistency loss

        Returns:
            tuple: (total_loss, pull_loss, push_loss, consistency_loss)
        """
        B, N, C, H, W = features.shape
        device = features.device

        total_pull_loss = 0.0
        total_push_loss = 0.0
        total_consistency_loss = 0.0

        # Store mask embeddings for each batch and mask index for consistency computation
        # Structure: {b: {mask_idx: [mean_feat_view0, mean_feat_view1, ...]}}
        batch_mask_embeddings = {}

        for b in range(B):
            batch_mask_embeddings[b] = {}
            # For each view
            for view_idx in range(N):
                feat = features[b, view_idx]  # (C, H, W)
                feat = feat.permute(1, 2, 0).reshape(-1, C)  # (H*W, C)

                # instances[b] shape: (N, H, W, C_mask)
                # For this view, get (H, W, C_mask)
                masks_view = instances[b][view_idx]  # (H, W, C_mask)
                if masks_view is None or masks_view.numel() == 0:
                    continue
                if masks_view.dim() == 2:  # (H, W) single mask, unsqueeze to (H, W, 1)
                    masks_view = masks_view.unsqueeze(-1)
                Hm, Wm, C_mask = masks_view.shape
                # if Hm != H or Wm != W:
                #     # Resize masks to (H, W)
                #     masks_view = resize_masks(masks_view.permute(2, 0, 1), (H, W)).permute(1, 2, 0)  # (H, W, C_mask)
                #     Hm, Wm, C_mask = masks_view.shape

                instance_means = []
                pull_loss = 0.0
                valid_mask_count = 0

                for mask_idx in range(C_mask):
                    mask = masks_view[..., mask_idx]  # (H, W), bool or 0/1
                    mask = (mask > 0)  # Only keep valid region
                    mask_flat = mask.view(-1)
                    if mask_flat.sum() < min_mask_pixels:
                        continue  # Skip tiny instances

                    pixel_feats = feat[mask_flat]  # (num_pixels, C)
                    if pixel_feats.shape[0] == 0:
                        continue
                    mean_feat = pixel_feats.mean(dim=0, keepdim=True)  # (1, C)

                    # Pull loss: pixels within same mask should be close
                    pull = torch.sqrt(((pixel_feats - mean_feat) ** 2).sum(dim=1))  # (num_pixels,)
                    pull = F.relu(pull - delta_pull).mean()
                    pull_loss += pull
                    valid_mask_count += 1

                    # Store mean embedding for consistency loss
                    if mask_idx not in batch_mask_embeddings[b]:
                        batch_mask_embeddings[b][mask_idx] = []
                    batch_mask_embeddings[b][mask_idx].append(mean_feat.squeeze(0))  # (C,)

                    instance_means.append(mean_feat)

                if valid_mask_count > 0:
                    total_pull_loss += pull_loss / valid_mask_count

                # Push loss: different masks should be far apart
                if len(instance_means) > 1:
                    means = torch.cat(instance_means, dim=0)  # (num_valid_masks, C)
                    dist_mat = torch.cdist(means, means, p=2)  # (num_valid_masks, num_valid_masks)
                    eye = torch.eye(len(means), device=device).bool()
                    push_loss = F.relu(delta_push - dist_mat)[~eye].mean()
                    total_push_loss += push_loss

        # Second pass: compute consistency loss across views
        for b in range(B):
            for mask_idx, view_embeddings in batch_mask_embeddings[b].items():
                if len(view_embeddings) < 2:
                    continue  # Need at least 2 views for consistency
                mask_embeddings = torch.stack(view_embeddings, dim=0)  # (num_views, C)
                dist_mat = torch.cdist(mask_embeddings, mask_embeddings, p=2)  # (num_views, num_views)
                eye = torch.eye(len(mask_embeddings), device=device).bool()
                consistency_loss = F.relu(dist_mat[~eye] - delta_consistency).mean()
                total_consistency_loss += consistency_loss

        # Average losses
        avg_pull = total_pull_loss / (B * N) if B * N > 0 else 0
        avg_push = total_push_loss / (B * N) if B * N > 0 else 0

        # Count total mask instances across all batches and views
        total_mask_instances = sum(
            1 for batch_embeddings in batch_mask_embeddings.values()
            for mask_embeddings in batch_embeddings.values() if len(mask_embeddings) >= 2
        )
        avg_consistency = total_consistency_loss / total_mask_instances if total_mask_instances > 0 else 0

        # Combine losses with weights
        total_loss = (
            weight_pull * avg_pull +
            weight_push * avg_push +
            weight_consistency * avg_consistency
        )

        return total_loss, avg_pull, avg_push, avg_consistency



        
