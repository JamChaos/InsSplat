# Copilot Instructions for AnySplat

## Project Overview
- **AnySplat** implements feed-forward 3D Gaussian Splatting from unconstrained views, using a transformer-based geometry encoder and multiple decoder heads.
- The pipeline: uncalibrated images → geometry encoder → decoder heads (Gaussian params, depth, camera pose) → differentiable voxelization → multi-view rendering → RGB/depth/geometry supervision.
- Key files: `src/model/model/anysplat.py` (main model), `src/main.py` (training entry), `demo_gradio.py` (Gradio demo), `inference.py` (inference), `src/utils/`, `src/misc/`.

## Developer Workflows
- **Environment**: Python 3.10+, PyTorch 2.2.0, CUDA 12.1. Use `requirements.txt` for dependencies.
- **Training**: Single node: `python src/main.py +experiment=dl3dv trainer.num_nodes=1`. Multi-node: see README for `torchrun` command.
- **Inference**: Use `inference.py` or see README for model loading and image processing example.
- **Demo**: Run `python demo_gradio.py` for a Gradio UI (downloads weights/config automatically).
- **Evaluation**: `python src/eval_nvs_semantic_head.py --help` (novel-view RGB and semantics), `python src/eval_nvs_ins.py --help` (instance tracking).
- **Post-optimization**: `python src/post_opt/simple_trainer.py default --data_dir ...`
- **Dataset prep**: Use DL3DV as-is, or follow [CUT3R's instructions](https://github.com/naver/dust3r/tree/main?tab=readme-ov-file#datasets) for others.

## Project-Specific Conventions
- **Config**: Uses Hydra YAML configs in `config/` (see `main.yaml`, `experiment/`, etc.).
- **Model loading**: Use `AnySplat.from_pretrained(...)` for Hugging Face integration.
- **Image shape**: Images are expected as `[1, K, 3, 448, 448]` tensors for inference.
- **External code**: `src/model/encoder/backbone/croco/` is mostly unmodified from CROCO; some files from DUSt3R.
- **Outputs**: Results, logs, and checkpoints are written to `output/` and `outputs/`.

## Patterns & Integration
- **Modular structure**: Model, loss, dataset, and experiment configs are separated under `config/`.
- **Pretrained models**: Downloaded automatically for demo/inference; see Hugging Face links in README.
- **Visualization**: Use `debug_vis/` and `mask_visualization/` for debugging and visual outputs.
- **Assets**: Static images and demo assets in `assets/`.

## Examples
- **Model usage**:
  ```python
  from src.model.model.anysplat import AnySplat
  model = AnySplat.from_pretrained("lhjiang/anysplat")
  ...
  gaussians, pred_context_pose = model.inference(images)
  ```
- **Training**:
  ```bash
  python src/main.py +experiment=dl3dv trainer.num_nodes=1
  ```

## References
- See `README.md` for full workflow, dataset, and citation details.
- For backbone details, see `src/model/encoder/backbone/croco/README.md`.

---
If any workflow, config, or integration is unclear, please ask for clarification or check the referenced files.
