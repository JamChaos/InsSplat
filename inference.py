
import argparse
from pathlib import Path
import torch
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.misc.image_io import save_interpolated_video
from src.model.ply_export import export_ply
from src.model.model.anysplat import AnySplat, MODEL_PATH_HELP
from src.utils.image import process_image

def main():
    parser = argparse.ArgumentParser(description="Run InsSplat inference on a directory of images.")
    parser.add_argument(
        "--model",
        required=True,
        help=MODEL_PATH_HELP,
    )
    parser.add_argument("--image-dir", required=True, type=Path, help="Directory of input JPG or PNG images.")
    args = parser.parse_args()
    image_folder = args.image_dir.expanduser()
    if not image_folder.is_dir():
        parser.error(f"Image directory does not exist: {image_folder}")
    image_paths = sorted(
        path for path in image_folder.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        parser.error(f"No JPG or PNG images in {image_folder}")
    model = AnySplat.from_release(args.model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    
    # Load Images
    images = [process_image(str(path)) for path in image_paths]
    images = torch.stack(images, dim=0).unsqueeze(0).to(device) # [1, K, 3, 448, 448]
    b, v, _, h, w = images.shape
    
    # Run Inference
    gaussians, pred_context_pose = model.inference((images+1)*0.5)

    # Save the results
    pred_all_extrinsic = pred_context_pose['extrinsic']
    pred_all_intrinsic = pred_context_pose['intrinsic']
    save_interpolated_video(pred_all_extrinsic, pred_all_intrinsic, b, h, w, gaussians, image_folder, model.decoder)
    export_ply(gaussians.means[0], gaussians.scales[0], gaussians.rotations[0], gaussians.harmonics[0], gaussians.opacities[0], Path(image_folder) / "gaussians.ply")
    
if __name__ == "__main__":
    main()