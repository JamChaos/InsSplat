import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from einops import rearrange

@dataclass
class InsFeatureLossCfg:
    weight: float = 1.0
    mode: str = "cosine"      # options: "cosine", "l1", "mse"
    normalize: bool = True    # Whether to normalize feature vectors before computing L1/MSE

class InsFeatureLoss(nn.Module):
    def __init__(self, cfg: InsFeatureLossCfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, pred_feat: torch.Tensor, target_feat: torch.Tensor):
        """
        Compute the loss between rendered features and target features.
        
        Args:
            pred_feat: (..., C, H, W) rendered feature map (student output)
            target_feat: (..., C, H, W) feature map from the part head or teacher features (GT)
        """
        if pred_feat is None or target_feat is None:
            return torch.tensor(0.0, device=pred_feat.device if pred_feat is not None else 'cpu')

        # 1. Check shape alignment
        # Ensure that target_feat has the same spatial resolution as pred_feat
        if pred_feat.shape[-2:] != target_feat.shape[-2:]:
            target_feat = F.interpolate(
                target_feat, 
                size=pred_feat.shape[-2:], 
                mode='bilinear', 
                align_corners=False
            )

        # 2. Flatten the features for computation
        # The input may be either (B, V, C, H, W) or (B, C, H, W)
        # Flatten all non-channel dimensions into the batch dimension
        # -> (N, C)
        C, H, W = pred_feat.shape[-3:] # Assume the third dimension from the end is the channel dimension
        pred_flat = pred_feat.permute(0, 2, 3, 1).reshape(-1, C) if pred_feat.ndim == 4 else rearrange(pred_feat, "B V C H W -> (B V H W) C")
        target_flat = target_feat.permute(0, 2, 3, 1).reshape(-1, C) if target_feat.ndim == 4 else rearrange(target_feat, "B V C H W -> (B V H W) C")

        loss = 0.0

        if self.cfg.mode == "cosine":
            # Cosine Similarity Loss: L = 1 - cos(pred, target)
            # eps avoids division by zero
            # pred_norm = F.normalize(pred_flat, p=2, dim=1, eps=1e-8)
            # target_norm = F.normalize(target_flat, p=2, dim=1, eps=1e-8)
            
            # cosine_similarity returns a per-sample similarity score in [-1, 1]
            cos_sim = F.cosine_similarity(pred_flat, target_flat, dim=1)
            loss = (1.0 - cos_sim).mean()

        elif self.cfg.mode == "l1":
            if self.cfg.normalize:
                pred_flat = F.normalize(pred_flat, p=2, dim=1, eps=1e-8)
                target_flat = F.normalize(target_flat, p=2, dim=1, eps=1e-8)
            loss = F.l1_loss(pred_flat, target_flat, reduction='mean')
            
        elif self.cfg.mode == "mse":
            if self.cfg.normalize:
                pred_flat = F.normalize(pred_flat, p=2, dim=1, eps=1e-8)
                target_flat = F.normalize(target_flat, p=2, dim=1, eps=1e-8)
            loss = F.mse_loss(pred_flat, target_flat, reduction='mean')
        
        else:
            raise ValueError(f"Unknown loss mode: {self.cfg.mode}")

        return loss * self.cfg.weight

@dataclass
class AvgInsFeatureLossCfg:
    weight: float = 0.01
    mode: str = "cosine"      # options: "cosine", "l1", "mse"
    ignore_index: int = 0    # Ignored background/invalid ID (e.g. -1)

class AvgInsFeatureLoss(nn.Module):
    def __init__(self, cfg: AvgInsFeatureLossCfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, render_feat: torch.Tensor, pred_feat: torch.Tensor, mask: torch.Tensor):
        """
        Compute the consistency loss for instance features:
        Use pred_feat (reference features) and mask to compute the mean feature (prototype) for each instance.
        Then compute the distance between each instance pixel in render_feat (rendered features) and the corresponding prototype.
        Aggregate across views: the same ID across all views within a batch is treated as the same instance.

        Args:
            render_feat: (B, V, C, H, W) rendered feature map (student)
            pred_feat: (B, V, C, H, W) reference features used to compute means (teacher/encoder output)
            mask: (B, V, H, W) or (B, V, 1, H, W) corresponding instance-ID mask
        """
        if render_feat is None or pred_feat is None or mask is None:
            return torch.tensor(0.0, device=render_feat.device if render_feat is not None else 'cpu')

        # 1. Align shapes using render_feat as the reference
        H, W = render_feat.shape[-2:]

        # Handle the optional channel dimension in the mask
        if mask.ndim == 5 and mask.shape[2] == 1:
            mask = mask.squeeze(2) # (B, V, H, W)
        
        # If the mask resolution does not match, resize it with nearest-neighbor interpolation
        if mask.shape[-2:] != (H, W):
             B_m, V_m, H_m, W_m = mask.shape
             mask_reshaped = mask.view(B_m * V_m, 1, H_m, W_m).float()
             mask_reshaped = F.interpolate(mask_reshaped, size=(H, W), mode='nearest')
             mask = mask_reshaped.view(B_m, V_m, H, W).long()

        # If the pred/reference feature resolution does not match, resize it with bilinear interpolation
        if pred_feat.shape[-2:] != (H, W):
             B_p, V_p, C_p = pred_feat.shape[:3]
             pred_feat_reshaped = pred_feat.view(B_p * V_p, C_p, *pred_feat.shape[-2:])
             pred_feat_reshaped = F.interpolate(pred_feat_reshaped, size=(H, W), mode='bilinear', align_corners=False)
             pred_feat = pred_feat_reshaped.view(B_p, V_p, C_p, H, W)

        B, V, C, _, _ = render_feat.shape
        
        # 2. Flatten spatial dimensions while keeping batch isolation
        # render: (B, V, C, H, W) -> (B, N_pixels, C)
        render_flat = render_feat.permute(0, 1, 3, 4, 2).reshape(B, -1, C) 
        # pred: (B, V, C, H, W) -> (B, N_pixels, C)
        pred_flat = pred_feat.permute(0, 1, 3, 4, 2).reshape(B, -1, C)
        # mask: (B, V, H, W) -> (B, N_pixels)
        mask_flat = mask.view(B, -1)
        
        total_loss = 0.0

        for b in range(B):
            b_render = render_flat[b]   # (N_pixels, C)
            b_pred = pred_flat[b]       # (N_pixels, C)
            b_mask = mask_flat[b]       # (N_pixels,)
            
            valid = b_mask != self.cfg.ignore_index
            b_mask = b_mask[valid]
            b_pred = b_pred[valid]
            b_render = b_render[valid]

            b_render = F.normalize(b_render, p=2, dim=1, eps=1e-8)
            b_pred = F.normalize(b_pred, p=2, dim=1, eps=1e-8)

            # Get all instance IDs appearing in the current batch item
            unique_ids, inv = torch.unique(b_mask, return_inverse=True)
            K = unique_ids.shape[0]
            # sum
            proto_sum = torch.zeros(K, b_pred.shape[1], device=b_pred.device)
            proto_sum.index_add_(0, inv, b_pred)

            # count
            counts = torch.zeros(K, device=b_pred.device)
            counts.index_add_(0, inv, torch.ones_like(inv, dtype=torch.float))

            # mean
            prototype = proto_sum / (counts[:, None] + 1e-6)

            # prototype detach + normalize
            prototype = prototype.detach()
            prototype = F.normalize(prototype, dim=1)

            # Prototype corresponding to each pixel
            proto_per_pixel = prototype[inv]   # (N_valid, C)

            # Compute instance weights: smaller inst_weight gives a larger gradient
            # inst_weight = 1.0 / counts[inv].sqrt()  # (N_valid,)

            # cosine loss
            cos_sim = (b_render * proto_per_pixel).sum(dim=-1)  # (N_valid,)
            pixel_loss = (1.0 - cos_sim) #* inst_weight       # (N_valid,)

            # Aggregate over all pixels
            loss = pixel_loss.mean()  # or sum() / N_valid


            total_loss += loss
            
        return (total_loss / B) * self.cfg.weight