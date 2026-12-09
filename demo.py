
import argparse
from pathlib import Path
import torch
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.misc.image_io import save_interpolated_video
from src.model.model.anysplat import AnySplat, MODEL_PATH_HELP
from src.utils.image import process_image

# Load the model from Hugging Face
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help=MODEL_PATH_HELP)
parser.add_argument("--images", required=True, nargs="+", help="Paths to the input images, in view order.")
args = parser.parse_args()
model = AnySplat.from_release(args.model)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()
for param in model.parameters():
    param.requires_grad = False

images = [process_image(path) for path in args.images]
images = torch.stack(images, dim=0).unsqueeze(0).to(device) # [1, K, 3, 448, 448]
b, v, _, h, w = images.shape

# Run Inference
gaussians, pred_context_pose = model.inference((images+1)*0.5)

pred_all_extrinsic = pred_context_pose['extrinsic']
pred_all_intrinsic = pred_context_pose['intrinsic']
image_folder = "output"
save_interpolated_video(pred_all_extrinsic, pred_all_intrinsic, b, h, w, gaussians, image_folder, model.decoder)