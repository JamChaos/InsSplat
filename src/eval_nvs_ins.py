import os
from pathlib import Path
import sys
import json
import gzip
import argparse
from evaluation import metrics
import numpy as np
from PIL import Image
import torch.nn.functional as F
import torch
import torch.nn as nn
import torchvision
from einops import rearrange
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from misc.image_io import save_image, save_interpolated_video
from src.utils.image import process_image
from src.model.types import Gaussians
from src.model.model.anysplat import AnySplat, MODEL_PATH_HELP, resolve_release_directory
from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
import clip
from sklearn.neighbors import NearestNeighbors
from torch_geometric.nn import knn_graph
from torch_scatter import scatter_mean
from typing import Dict, List, Tuple, Optional

# try:
#     from cuml.cluster.hdbscan import HDBSCAN
# except:
from hdbscan import HDBSCAN

CLUSTERING_CONFIG = {
    'eps': 0.06,
    'min_samples': 100,
    'min_cluster_size': 500,
    'knn_k': 20
}
IGNORE_INSTANCE_IDS = {0, -1}
def setup_args():
    """Set up command-line arguments for the eval instance script."""
    parser = argparse.ArgumentParser(description='Test AnySplat on NVS evaluation')
    parser.add_argument('--data_dir', type=str,default='/data/JamChaos/Scannetpp/scannetpp_v2_IGGT/IGGT_Benchmark/3D Tracking Benchmark/scannetpp', help='Path to NVS dataset')
    parser.add_argument('--output_path', type=str, default="outputs/track", help='Path to output directory')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model', help=MODEL_PATH_HELP)
    source.add_argument('--ckpt_path', type=Path, help='Local Lightning checkpoint')
    parser.add_argument('--config_path', type=Path, help='Training YAML for a local checkpoint')
    parser.add_argument('--no_stu_metrics', action='store_true', help='Skip part_feat_student clustering and metrics')
    parser.add_argument('--no_tea_metrics', action='store_true', help='Skip part_feat_teacher clustering and metrics')
    args = parser.parse_args()
    if args.config_path and not args.ckpt_path:
        parser.error('--config_path requires --ckpt_path')
    return args
@torch.no_grad()
def _load_and_process_gt_mask(label_path: Path, size: Tuple[int, int]) -> np.ndarray:
    mask = np.load(label_path).astype(np.int32)
    mask_pil = Image.fromarray(mask)
    
    th, tw = size
    w, h = mask_pil.size
    
    # Scale to cover target size (resize short edge)
    scale = max(tw / w, th / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    
    # Nearest neighbor for label preservation
    mask_pil = mask_pil.resize((new_w, new_h), resample=Image.NEAREST)
    
    # Center Crop
    left = (new_w - tw) // 2
    top = (new_h - th) // 2
    
    mask_pil = mask_pil.crop((left, top, left + tw, top + th))
    return np.array(mask_pil).astype(np.int32)
@torch.no_grad()
def _cluster_features_to_masks(features: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    features: (V, H, W, C) with C=8
    return: list of (H, W) int masks per view
    """
    v, h, w, c = features.shape

    # all_pixels = features.reshape(-1, c)  # (V*H*W, C)
    # The snippet implies processing the whole batch if V > 1, 
    # but let's stick to the prompt's logic which seems to handle (N, H, W) where N=V.
    
    all_pixels = features.reshape(-1, c) # (V*H*W, C)

    hdbscan_cluster = HDBSCAN(
        cluster_selection_epsilon=CLUSTERING_CONFIG['eps'],
        min_samples=CLUSTERING_CONFIG['min_samples'],
        min_cluster_size=CLUSTERING_CONFIG['min_cluster_size'],
        allow_single_cluster=False,
    ).fit(all_pixels)
    
    all_labels = hdbscan_cluster.labels_  # (V*H*W,)
    invalid_label_mask = all_labels == -1

    # Use KNN to assign labels to pixels with invalid labels (-1)
    if invalid_label_mask.sum() > 0:
        if invalid_label_mask.sum() == len(invalid_label_mask):
            # If everything is invalid, set everything to 0
            all_labels = np.zeros_like(all_labels)
        else:
            valid_pixels = all_pixels[~invalid_label_mask]
            invalid_pixels = all_pixels[invalid_label_mask]
            valid_labels = all_labels[~invalid_label_mask]
            nbrs = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(valid_pixels)
            distances, indices = nbrs.kneighbors(invalid_pixels)
            indices = indices[:, 0]
            all_labels[invalid_label_mask] = valid_labels[indices]

    # Shift labels so they start from 1 (0 reserved for background if needed, though here 0 is a valid cluster ID from HDBSCAN usually starting at 0. 
    # original code did +1. If we follow typical mask logic where 0 is bg, we should shift. 
    # HDBSCAN output: 0..K-1. -1 was noise.
    # The KNN step filled -1 with valid labels (0..K-1).
    # So now all_labels are 0..K-1.
    # If we want 1-based instance IDs, we do +1.
    all_labels = all_labels + 1
    
    # Reshape back to (V, H, W)
    masks_np = all_labels.reshape(v, h, w).astype(np.int32)

    print("Applying the colormap...")
    # Assign colors globally so the same label has the same color across all views
    unique_labels = np.unique(masks_np)
    unique_labels_no_noise = unique_labels[unique_labels != -1]
    n_colors = len(unique_labels_no_noise)
    cmap = plt.colormaps.get_cmap('jet')
    color_map = {
        label: list(cmap(j / (n_colors - 1))[:3]) if n_colors > 1 else list(cmap(0.5)[:3])
        for j, label in enumerate(unique_labels_no_noise)
    }
    color_map[-1] = [0, 0, 0]
    colored_masks = np.zeros((v, h, w, 3), dtype=np.uint8)
    for i in range(v):
        labels = masks_np[i].reshape(-1)
        colored_pixels = np.array([color_map[label] for label in labels])
        colored_pixels_uint8 = (colored_pixels * 255).astype(np.uint8)
        colored_masks[i] = colored_pixels_uint8.reshape(h, w, 3)
    return [masks_np[i] for i in range(v)], colored_masks


@torch.no_grad()
def _save_colored_masks(
    colored_masks: np.ndarray,
    image_names: List[str],
    output_path: Path,
    sub_dir: str,
    scene_name: str,
) -> None:
    save_dir = output_path / sub_dir / scene_name
    save_dir.mkdir(parents=True, exist_ok=True)

    num_frames = min(len(image_names), colored_masks.shape[0])
    for idx in range(num_frames):
        frame_stem = Path(image_names[idx]).stem
        out_path = save_dir / f"{frame_stem}.png"
        Image.fromarray(colored_masks[idx]).save(out_path)

@torch.no_grad()
def _prepare_tracking_matching(
    gt_masks: List[np.ndarray],
    pred_masks: List[np.ndarray],
) -> Dict[str, object]:
    if not gt_masks or not pred_masks:
        return {
            "gt_masks": [],
            "pred_masks": [],
            "gt_ids": [],
            "pred_ids": [],
            "gt_to_pred_map": {},
        }

    num_frames = min(len(gt_masks), len(pred_masks))
    gt_masks = [m.astype(np.int32) for m in gt_masks[:num_frames]]
    pred_masks = pred_masks[:num_frames]

    resized_pred_masks: List[np.ndarray] = []
    for gt_mask, pred_mask in zip(gt_masks, pred_masks):
        if pred_mask.shape != gt_mask.shape:
            h, w = gt_mask.shape
            pred_pil = Image.fromarray(pred_mask.astype(np.int32))
            pred_pil = pred_pil.resize((w, h), resample=Image.NEAREST)
            pred_mask = np.array(pred_pil).astype(np.int32)
        resized_pred_masks.append(pred_mask.astype(np.int32))
    pred_masks = resized_pred_masks

    gt_ids = sorted(
        int(gid)
        for mask in gt_masks
        for gid in np.unique(mask)
        if int(gid) not in IGNORE_INSTANCE_IDS
    )
    gt_ids = sorted(set(gt_ids))
    pred_ids = sorted(
        int(pid)
        for mask in pred_masks
        for pid in np.unique(mask)
        if int(pid) not in IGNORE_INSTANCE_IDS
    )
    pred_ids = sorted(set(pred_ids))

    gt_to_pred_map: Dict[int, int] = {}
    if not gt_ids or not pred_ids:
        return {
            "gt_masks": gt_masks,
            "pred_masks": pred_masks,
            "gt_ids": gt_ids,
            "pred_ids": pred_ids,
            "gt_to_pred_map": gt_to_pred_map,
        }

    gt_idx_map = {gid: i for i, gid in enumerate(gt_ids)}
    pred_idx_map = {pid: i for i, pid in enumerate(pred_ids)}
    num_gt = len(gt_ids)
    num_pred = len(pred_ids)

    inter_total = np.zeros((num_gt, num_pred), dtype=np.float64)
    gt_area_total = np.zeros(num_gt, dtype=np.float64)
    pred_area_total = np.zeros(num_pred, dtype=np.float64)

    for gt_mask, pred_mask in zip(gt_masks, pred_masks):
        gt_vals, gt_inv = np.unique(gt_mask, return_inverse=True)
        pred_vals, pred_inv = np.unique(pred_mask, return_inverse=True)

        conf = np.histogram2d(
            gt_inv.ravel(),
            pred_inv.ravel(),
            bins=(len(gt_vals), len(pred_vals)),
        )[0].astype(np.float64)
        gt_areas = np.bincount(gt_inv.ravel(), minlength=len(gt_vals)).astype(np.float64)
        pred_areas = np.bincount(pred_inv.ravel(), minlength=len(pred_vals)).astype(np.float64)

        valid_gt_local = [i for i, gid in enumerate(gt_vals) if int(gid) not in IGNORE_INSTANCE_IDS]
        valid_pred_local = [j for j, pid in enumerate(pred_vals) if int(pid) not in IGNORE_INSTANCE_IDS]

        for i in valid_gt_local:
            gid = int(gt_vals[i])
            gt_area_total[gt_idx_map[gid]] += gt_areas[i]
        for j in valid_pred_local:
            pid = int(pred_vals[j])
            pred_area_total[pred_idx_map[pid]] += pred_areas[j]

        for i in valid_gt_local:
            gid = int(gt_vals[i])
            gi = gt_idx_map[gid]
            for j in valid_pred_local:
                pid = int(pred_vals[j])
                pj = pred_idx_map[pid]
                inter = conf[i, j]
                if inter > 0:
                    inter_total[gi, pj] += inter

    union_total = gt_area_total[:, None] + pred_area_total[None, :] - inter_total
    iou_matrix = np.divide(
        inter_total,
        union_total,
        out=np.zeros_like(inter_total),
        where=union_total > 0,
    )

    # Prefer one-to-one global matching; fallback to per-row best match.
    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(iou_matrix, maximize=True)
        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] > 0:
                gt_to_pred_map[gt_ids[int(r)]] = pred_ids[int(c)]
    except Exception:
        best_pred_idx = np.argmax(iou_matrix, axis=1)
        best_pred_iou = iou_matrix[np.arange(num_gt), best_pred_idx]
        for gi, iou in enumerate(best_pred_iou):
            if iou > 0:
                gt_to_pred_map[gt_ids[gi]] = pred_ids[int(best_pred_idx[gi])]

    return {
        "gt_masks": gt_masks,
        "pred_masks": pred_masks,
        "gt_ids": gt_ids,
        "pred_ids": pred_ids,
        "gt_to_pred_map": gt_to_pred_map,
    }

@torch.no_grad()
def _build_instance_color_map(instance_ids: List[int]) -> Dict[int, Tuple[int, int, int]]:
    color_map: Dict[int, Tuple[int, int, int]] = {0: (0, 0, 0), -1: (0, 0, 0)}
    if not instance_ids:
        return color_map
    cmap = plt.colormaps.get_cmap("tab20")
    n = len(instance_ids)
    for idx, instance_id in enumerate(instance_ids):
        denom = max(n - 1, 1)
        color = cmap(idx / denom)[:3]
        color_map[int(instance_id)] = tuple(int(round(c * 255)) for c in color)
    return color_map

@torch.no_grad()
def _colorize_instance_mask(mask: np.ndarray, color_map: Dict[int, Tuple[int, int, int]]) -> np.ndarray:
    h, w = mask.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    for instance_id in np.unique(mask):
        instance_id = int(instance_id)
        color = color_map.get(instance_id, (0, 0, 0))
        color_img[mask == instance_id] = np.array(color, dtype=np.uint8)
    return color_img

@torch.no_grad()
def _save_gt_pred_track_masks(
    gt_masks: List[np.ndarray],
    pred_masks: List[np.ndarray],
    image_names: List[str],
    output_path: Path,
    scene_name: str,
    pred_tag: str,
) -> None:
    match_data = _prepare_tracking_matching(gt_masks, pred_masks)
    gt_masks_eval: List[np.ndarray] = match_data["gt_masks"]  # type: ignore[assignment]
    pred_masks_eval: List[np.ndarray] = match_data["pred_masks"]  # type: ignore[assignment]
    gt_ids: List[int] = match_data["gt_ids"]  # type: ignore[assignment]
    gt_to_pred: Dict[int, int] = match_data["gt_to_pred_map"]  # type: ignore[assignment]

    if not gt_masks_eval:
        return

    track_gt_npy_dir = output_path / "track_gt_mask_npy" / scene_name
    track_pred_npy_dir = output_path / f"track_{pred_tag}_mask_npy" / scene_name
    track_gt_vis_dir = output_path / "track_gt_vis" / scene_name
    track_pred_vis_dir = output_path / f"track_{pred_tag}_vis" / scene_name
    track_cmp_dir = output_path / f"track_gt_vs_{pred_tag}" / scene_name
    mapping_dir = output_path / f"track_{pred_tag}_mapping"
    for folder in [
        track_gt_npy_dir,
        track_pred_npy_dir,
        track_gt_vis_dir,
        track_pred_vis_dir,
        track_cmp_dir,
        mapping_dir,
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    color_map = _build_instance_color_map(gt_ids)

    num_frames = min(len(gt_masks_eval), len(pred_masks_eval), len(image_names))
    for idx in range(num_frames):
        frame_stem = Path(image_names[idx]).stem
        gt_mask = gt_masks_eval[idx]
        pred_mask = pred_masks_eval[idx]

        gt_track_mask = np.zeros_like(gt_mask, dtype=np.int32)
        pred_track_mask = np.zeros_like(pred_mask, dtype=np.int32)

        for gt_id in gt_ids:
            gt_track_mask[gt_mask == gt_id] = gt_id
            pred_id = gt_to_pred.get(gt_id, None)
            if pred_id is not None:
                pred_track_mask[pred_mask == pred_id] = gt_id

        np.save(track_gt_npy_dir / f"{frame_stem}.npy", gt_track_mask)
        np.save(track_pred_npy_dir / f"{frame_stem}.npy", pred_track_mask)

        gt_vis = _colorize_instance_mask(gt_track_mask, color_map)
        pred_vis = _colorize_instance_mask(pred_track_mask, color_map)
        Image.fromarray(gt_vis).save(track_gt_vis_dir / f"{frame_stem}.png")
        Image.fromarray(pred_vis).save(track_pred_vis_dir / f"{frame_stem}.png")

        cmp_vis = np.concatenate([gt_vis, pred_vis], axis=1)
        Image.fromarray(cmp_vis).save(track_cmp_dir / f"{frame_stem}.png")

    mapping_path = mapping_dir / f"{scene_name}.json"
    with open(mapping_path, "w") as f:
        json.dump(
            {
                "scene": scene_name,
                "prediction": pred_tag,
                "tracked_gt_ids": gt_ids,
                "gt_to_pred_map": {str(k): int(v) for k, v in gt_to_pred.items()},
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

@torch.no_grad()
def _compute_temporal_metrics_from_pred_masks(
    gt_masks: List[np.ndarray],
    pred_masks: List[np.ndarray],
    iou_threshold: float,
) -> Dict[str, float]:
    match_data = _prepare_tracking_matching(gt_masks, pred_masks)
    gt_masks = match_data["gt_masks"]  # type: ignore[assignment]
    pred_masks = match_data["pred_masks"]  # type: ignore[assignment]
    gt_ids = match_data["gt_ids"]  # type: ignore[assignment]
    gt_to_pred_map = match_data["gt_to_pred_map"]  # type: ignore[assignment]

    if not gt_ids:
        return {"T-mIoU": 0.0, "T-SR": 0.0}

    per_object_tmiou: List[float] = []
    per_object_tsr: List[float] = []

    for gid in gt_ids:
        matched_pid = gt_to_pred_map.get(gid, None)
        frame_ious: List[float] = []

        for gt_mask, pred_mask in zip(gt_masks, pred_masks):
            gt_bin = (gt_mask == gid)
            if gt_bin.sum() == 0:
                continue

            if matched_pid is None:
                pred_bin = np.zeros_like(gt_bin, dtype=bool)
            else:
                pred_bin = (pred_mask == matched_pid)

            inter = np.logical_and(gt_bin, pred_bin).sum()
            union = np.logical_or(gt_bin, pred_bin).sum()
            frame_ious.append(float(inter / union) if union > 0 else 0.0)

        if not frame_ious:
            continue

        # T-mIoU(o) = (1/T) * sum_t IoU(M^o_t, M_hat^o_t)
        per_object_tmiou.append(float(np.mean(frame_ious)))
        # Thresholded success across all (visible) frames.
        per_object_tsr.append(float(np.all(np.array(frame_ious) >= iou_threshold)))

    if not per_object_tmiou:
        return {"T-mIoU": 0.0, "T-SR": 0.0}

    return {
        "T-mIoU": float(np.mean(per_object_tmiou)),
        "T-SR": float(np.mean(per_object_tsr)),
    }

@torch.no_grad()
def evaluate_temporal_tracking_metrics_from_model(
    gt_root: str,
    model: nn.Module,
    device: torch.device,
    iou_threshold: float = 0.5,
    output_path: Optional[str] = None,
    compute_stu_metrics: bool = True,
    compute_tea_metrics: bool = True,
) -> Dict[str, float]:
    # load images (same dir as GT)
    scene_dir = Path(gt_root)
    image_folder = scene_dir / "images"
    image_names = sorted([str(p) for p in image_folder.glob("frame_*.jpg") if "label_vis" not in p.name]) # There is an issue here
    images = [process_image(img_path) for img_path in image_names]

    ctx_indices = [idx for idx, _ in enumerate(image_names)]
    ctx_images = torch.stack([images[i] for i in ctx_indices], dim=0).unsqueeze(0).to(device)
    ctx_images = (ctx_images + 1) * 0.5
    b, v, _, h, w = ctx_images.shape

    ctx_cpu = ctx_images.detach().cpu().squeeze(0)  # [V,3,H,W]
    for i in range(ctx_cpu.shape[0]):
        save_dir = Path(output_path) / scene_dir.name / "context_images"
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = os.path.join(save_dir, f"ctx_{i:04d}.png")
        torchvision.utils.save_image(ctx_cpu[i].clamp(0, 1), out_path)

    # run inference
    encoder_output = model.encoder(
        ctx_images,
        global_step=0,
        visualization_dump={},
    )
    gaussians, pred_context_pose = encoder_output.gaussians, encoder_output.pred_context_pose
    num_context_view = ctx_images.shape[1]
    pred_all_context_extrinsic = pred_context_pose['extrinsic']
    pred_all_context_intrinsic = pred_context_pose['intrinsic']

    output = model.decoder.forward(
        gaussians,
        pred_all_context_extrinsic,
        pred_all_context_intrinsic,
        torch.ones(1, v, device=device) * 0.01,
        torch.ones(1, v, device=device) * 100,
        (h, w)
    )

    # === Extract features and cluster ===
    ins_feat = F.normalize(output.insfeatures.permute(0,1,3,4,2).detach().float(),dim=-1).cpu().numpy()         # (B,V,H,W,C)
    ins_feat = ins_feat[0]
    pred_masks_ins, colored_masks_ins = _cluster_features_to_masks(ins_feat)
    pred_masks_stu = None
    pred_masks_tea = None
    colored_masks_stu = None
    colored_masks_tea = None

    if compute_stu_metrics or compute_tea_metrics:
        distill_infos = encoder_output.distill_infos
        if compute_stu_metrics:
            stu_feat = F.normalize(
                distill_infos["part_feat_student"].permute(0, 1, 3, 4, 2).detach().float(),
                dim=-1,
            ).cpu().numpy()[0]
            pred_masks_stu, colored_masks_stu = _cluster_features_to_masks(stu_feat)
        if compute_tea_metrics:
            tea_feat = F.normalize(
                distill_infos["part_feat_teacher"].permute(0, 1, 3, 4, 2).detach().float(),
                dim=-1,
            ).cpu().numpy()[0]
            pred_masks_tea, colored_masks_tea = _cluster_features_to_masks(tea_feat)

    if output_path is not None:
        out_root = Path(output_path)
        scene_name = scene_dir.name
        _save_colored_masks(colored_masks_ins, image_names, out_root, "render", scene_name)
        if compute_stu_metrics and colored_masks_stu is not None:
            _save_colored_masks(colored_masks_stu, image_names, out_root, "stu", scene_name)
        if compute_tea_metrics and colored_masks_tea is not None:
            _save_colored_masks(colored_masks_tea, image_names, out_root, "tea", scene_name)

    # === Read GT ===
    gt_masks = []
    valid_frame_indices = []
    for frame_idx, img_path in enumerate(image_names):
        frame_stem = Path(img_path).stem  # frame_000000
        gt_path = image_folder / f"{frame_stem}_label.npy"
        if not gt_path.exists():
            continue
        gt_masks.append(_load_and_process_gt_mask(gt_path, (h, w)))
        valid_frame_indices.append(frame_idx)

    if not gt_masks:
        empty_metric = {"T-mIoU": 0.0, "T-SR": 0.0}
        results = {"output.insfeatures": empty_metric}
        if compute_stu_metrics:
            results["part_feat_student"] = empty_metric
        if compute_tea_metrics:
            results["part_feat_teacher"] = empty_metric
        return results

    pred_masks_ins = [pred_masks_ins[i] for i in valid_frame_indices]
    if compute_stu_metrics and pred_masks_stu is not None:
        pred_masks_stu = [pred_masks_stu[i] for i in valid_frame_indices]
    if compute_tea_metrics and pred_masks_tea is not None:
        pred_masks_tea = [pred_masks_tea[i] for i in valid_frame_indices]
    valid_image_names = [image_names[i] for i in valid_frame_indices]

    if output_path is not None:
        _save_gt_pred_track_masks(
            gt_masks=gt_masks,
            pred_masks=pred_masks_ins,
            image_names=valid_image_names,
            output_path=Path(output_path),
            scene_name=scene_dir.name,
            pred_tag="insfeatures",
        )
        if compute_tea_metrics and pred_masks_tea is not None:
            _save_gt_pred_track_masks(
                gt_masks=gt_masks,
                pred_masks=pred_masks_tea,
                image_names=valid_image_names,
                output_path=Path(output_path),
                scene_name=scene_dir.name,
                pred_tag="teacher",
            )

    # === Compute metrics ===
    metrics_ins = _compute_temporal_metrics_from_pred_masks(gt_masks, pred_masks_ins, iou_threshold)
    results = {"output.insfeatures": metrics_ins}
    if compute_stu_metrics and pred_masks_stu is not None:
        results["part_feat_student"] = _compute_temporal_metrics_from_pred_masks(
            gt_masks, pred_masks_stu, iou_threshold
        )
    if compute_tea_metrics and pred_masks_tea is not None:
        results["part_feat_teacher"] = _compute_temporal_metrics_from_pred_masks(
            gt_masks, pred_masks_tea, iou_threshold
        )
    return results

def _load_tracking_model(args: argparse.Namespace) -> AnySplat:
    from omegaconf import OmegaConf
    from src.config import load_typed_root_config

    if args.model and args.no_tea_metrics:
        return AnySplat.from_release(args.model)

    if args.model:
        # Frozen teacher parameters are stored only in the training checkpoint.
        directory = resolve_release_directory(args.model, ("training.ckpt", "train_config.yaml", "config.json"))
        ckpt_path = directory / "training.ckpt"
        cfg_raw = OmegaConf.load(directory / "train_config.yaml")
        export_cfg = OmegaConf.load(directory / "config.json")
        # Use the portable model settings, while keeping the training YAML's distillation switch.
        for key in ("iggt_init_checkpoint", "semantic_teacher_checkpoint", "semantic_teacher_python_paths"):
            if key in export_cfg.encoder_cfg:
                cfg_raw.model.encoder[key] = export_cfg.encoder_cfg[key]
    else:
        ckpt_path = args.ckpt_path.expanduser()
        config_path = args.config_path or ckpt_path.with_name("train_config.yaml")
        if args.config_path is None and not config_path.is_file():
            config_path = ckpt_path.parent.parent / ".hydra/config.yaml"
        cfg_raw = OmegaConf.load(config_path)

    cfg = load_typed_root_config(cfg_raw)
    model = AnySplat(cfg.model.encoder, cfg.model.decoder)
    print(f"Loading tracking weights from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=args.model is not None)
    state = checkpoint.get("state_dict", checkpoint)
    weights = {k.removeprefix("model."): v for k, v in state.items()}
    status = model.load_state_dict(weights, strict=False)
    if args.model and status.missing_keys:
        raise RuntimeError(f"Incomplete tracking checkpoint: {status.missing_keys}")
    return model


@torch.no_grad()
def evaluate_ins(args: argparse.Namespace):
    model = _load_tracking_model(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    root_dir = Path(args.data_dir)
    if (root_dir / "images").exists():
        scenes = [root_dir]
    else:
        scenes = sorted([d for d in root_dir.iterdir() if d.is_dir()])

    os.makedirs(args.output_path, exist_ok=True)

    all_metrics = {}
    for scene_path in scenes:
        metrics = evaluate_temporal_tracking_metrics_from_model(
            gt_root=str(scene_path),
            model=model,
            device=device,
            iou_threshold=0.5, 
            output_path=args.output_path,
            compute_stu_metrics=not args.no_stu_metrics,
            compute_tea_metrics=not args.no_tea_metrics,
        )
        print(json.dumps({scene_path.name: metrics}, indent=2, ensure_ascii=False))
        all_metrics[scene_path.name] = metrics

    print(json.dumps(all_metrics, indent=2, ensure_ascii=False))
    results_json = {
        "per_scene": all_metrics,
    }
        # === Compute and print averages ===
    if len(all_metrics) > 0:
        avg_metrics = {}
        # Use the first scene's data structure as a template (e.g. output.insfeatures -> T-mIoU)
        first_scene_metrics = next(iter(all_metrics.values()))
        
        for feat_key in first_scene_metrics.keys():
            avg_metrics[feat_key] = {}
            for metric_key in first_scene_metrics[feat_key].keys():
                # Collect this metric for the feature across all scenes
                values = [m[feat_key][metric_key] for m in all_metrics.values()]
                avg_val = sum(values) / len(values)
                avg_metrics[feat_key][metric_key] = avg_val
                
        print("\n=== Average Metrics ===")
        print(json.dumps(avg_metrics, indent=2, ensure_ascii=False))
        results_json["average"] = avg_metrics

    results_path = Path(args.output_path) / "ins_metrics_summary.json"
    with open(results_path, "w") as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False)

    return
        

if __name__ == "__main__":
    args = setup_args()
    evaluate_ins(args)
