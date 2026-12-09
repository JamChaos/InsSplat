<div align="center">

# InstanceSplat: Instance-Aware Feed-Forward 3D Gaussian Splatting for Scene Understanding

Minchao Jiang<sup>1,2</sup>, Xiaoxuan Ma<sup>3</sup>, Shunyu Jia<sup>4</sup>, Haoru Wang<sup>5</sup>, Zhang Liang<sup>4</sup>, Wentao Zhu<sup>2</sup>

<sup>1</sup>Shanghai Jiao Tong University &nbsp;&nbsp; <sup>2</sup>Eastern Institute of Technology, Ningbo<br>
<sup>3</sup>Carnegie Mellon University &nbsp;&nbsp; <sup>4</sup>Xidian University &nbsp;&nbsp; <sup>5</sup>Peking University

[Paper](https://arxiv.org/abs/2608.07144) · [Project Page](https://jamchaos.github.io/InsSplat/) · [Interactive Demo](https://jamchaos.github.io/InsSplat/#instance-demo-mount) · [BibTeX](#citation)

</div>

Official repository for InstanceSplat.

[Hugging Face · Model checkpoints](https://huggingface.co/Chaos620/anysplat-experiment-checkpoints)

## 📌 TODO

- ✅ Release the paper and project page
- ✅ Publish interactive demos and visual results
- ✅ Release the evaluation code
- ✅ Release the training code
- ✅ Release pretrained checkpoints
- ✅ Provide installation and data preparation instructions

## 🎬 Overview

InstanceSplat predicts instance-aware 3D Gaussians from pose-free multi-view images in a single forward pass. It jointly learns reconstruction, cross-view-consistent instance features, and language-aligned semantics, supporting novel-view synthesis, instance segmentation, and open-vocabulary scene understanding without per-scene optimization.

![InstanceSplat takes pose-free multi-view images and predicts instance-aware 3D Gaussians for reconstruction and scene understanding.](https://raw.githubusercontent.com/JamChaos/InsSplat/master/assets/readme/teaser.webp)

## Environment

Follow the installation instructions for AnySplat and IGGT to set up PyTorch, the CUDA rasterizer, and the instance clustering dependencies. Then clone this repository.

[AnySplat installation](https://github.com/OpenRobotLab/AnySplat#installation) · [IGGT installation](https://github.com/lifuguan/IGGT_official#installation)

```bash
git clone https://github.com/JamChaos/InsSplat.git
cd InsSplat
```

For the semantic model, install Uni3R's LSeg dependencies, place the Uni3R checkout at `../Uni3R`, and download its LSeg weights to `../Uni3R/checkpoints/pretrained_models/demo_e200.ckpt`. [Uni3R setup and weights](https://github.com/HorizonRobotics/Uni3R#readme)

## Data

| Use | Data | What to prepare |
| --- | --- | --- |
| Training | ScanNet | For instance supervision, we use the official ScanNet v2 filtered 2D instance masks. [ScanNet data documentation](https://github.com/ScanNet/ScanNet#data-organization) |
| Training | ScanNet++ | [InsScene-15K / processed_scannetpp_v2](https://huggingface.co/datasets/lifuguan/InsScene-15K/tree/main/processed_scannetpp_v2) |
| Training | RealEstate10K (RE10K) | [InsScene-15K / processed_re10k](https://huggingface.co/datasets/lifuguan/InsScene-15K/tree/main/processed_re10k) |
| Novel-view RGB and semantic evaluation | Uni3R's ScanNet test set | Extract `scannet_test` and keep the scene directories, `selected_seqs_test.json`, and `scannetv2-labels.combined.tsv` together. [Download scannet_test.tar (Journey9ni/LSM)](https://huggingface.co/datasets/Journey9ni/LSM/resolve/main/scannet_test.tar) · [Uni3R test data instructions](https://github.com/HorizonRobotics/Uni3R/blob/main/data_process/data.md) |
| Cross-view instance tracking | IGGT's ScanNet++ 3D Tracking Benchmark | Keep each scene's images and matching `*_label.npy` masks in its `images/` directory. [ScanNet++ tracking data](https://huggingface.co/datasets/lifuguan/IGGT_Benchmark/tree/main/3D%20Tracking%20Benchmark/scannetpp) |

The ScanNet training loader expects one `scene*` directory per scan with `color/`, `depth/`, `refined_ins_ids/`, and `scene_poses_intrinsics.npz`. The ScanNet++ training root should contain the scene directories and `valid.json`.

## Model weights

| Model | Training data | Files |
| --- | --- | --- |
| Novel-view RGB and semantics | ScanNet and ScanNet++ | [Weights and training YAML](https://huggingface.co/Chaos620/anysplat-experiment-checkpoints/tree/main/scannet-scannetpp) |
| Cross-view instance tracking | ScanNet, ScanNet++, and RE10K | [Weights and training YAML](https://huggingface.co/Chaos620/anysplat-experiment-checkpoints/tree/main/scannet-scannetpp-re10k) |

For evaluation, pass a local directory containing `config.json` and `model.safetensors` to `--model`, or use a Hugging Face folder URL from the table.

## Training

Both models use `src/main.py`. Download the corresponding `train_config.yaml` from the table above. The examples below start a new two-GPU run using that configuration and the pretrained IGGT weights. To resume a run, replace `checkpointing.load=null` with the path to your Lightning checkpoint. [IGGT initialization weights](https://huggingface.co/lifuguan/IGGT_official/blob/main/iggt_checkpoint.pth)

Set the paths to your extracted **training** scenes and IGGT weights:

```bash
export SCANNET_ROOT=/path/to/processed_scannet
export SCANNETPP_ROOT=/path/to/processed_scannetpp_v2
export IGGT_CKPT=/path/to/iggt_checkpoint.pth
```

**ScanNet + ScanNet++.** Point `--config-dir` to the directory containing the training YAML for this dataset combination.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 src/main.py \
  --config-dir /path/to/model-config --config-name train_config \
  "dataset.scannet.roots=[$SCANNET_ROOT]" "dataset.scannetpp.roots=[$SCANNETPP_ROOT]" \
  "++model.encoder.iggt_init_checkpoint=$IGGT_CKPT" \
  "model.encoder.semantic_teacher_python_paths=[$PWD/../Uni3R]" \
  "model.encoder.semantic_teacher_checkpoint=$PWD/../Uni3R/checkpoints/pretrained_models/demo_e200.ckpt" \
  checkpointing.load=null wandb.mode=offline
```

**ScanNet + ScanNet++ + RE10K.** Use the training YAML for this dataset combination. The original schedule runs to 30,000 steps. The released checkpoint is from step 26,000.

```bash
export RE10K_ROOT=/path/to/processed_re10k
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 src/main.py \
  --config-dir /path/to/model-config --config-name train_config \
  "dataset.scannet.roots=[$SCANNET_ROOT]" "dataset.scannetpp.roots=[$SCANNETPP_ROOT]" \
  "dataset.re10k.roots=[$RE10K_ROOT]" "++model.encoder.iggt_init_checkpoint=$IGGT_CKPT" \
  checkpointing.load=null wandb.mode=offline
```

## Evaluation

### Novel-view RGB and semantics on ScanNet

Use the semantic model and Uni3R's ScanNet test directory. The evaluator reads the semantic head type from the model configuration and reports RGB metrics (PSNR, SSIM, LPIPS) and semantic metrics (mIoU, mAcc, pAcc) for each input view count.

```bash
python src/eval_nvs_semantic_head.py --model /path/to/semantic-model \
  --data-dir /path/to/scannet_test --num-views 2 4 8 16 \
  --output-path outputs/scannet
```

Results are saved to `outputs/scannet/all_view_metrics_summary.json`.

### Cross-view instance tracking on ScanNet++

Pass a model with instance features and the path to IGGT's ScanNet++ tracking split. The evaluator matches rendered instances across views.

```bash
python src/eval_nvs_ins.py --model /path/to/model \
  --data_dir "/path/to/3D Tracking Benchmark/scannetpp" \
  --output_path outputs/tracking --no_stu_metrics --no_tea_metrics
```

In `outputs/tracking/ins_metrics_summary.json`, read `average` → `output.insfeatures`. **T-mIoU** averages each object's mask IoU over its visible views. **T-SR** counts an object as successfully tracked when its IoU reaches 0.5 in every visible view. Both are reported as fractions. To evaluate the frozen IGGT teacher as well, omit `--no_tea_metrics` and use a model folder that also contains `training.ckpt` and `train_config.yaml`.

## 📧 Contact

For questions about this work, please open an [issue](https://github.com/JamChaos/InsSplat/issues).

<a id="citation"></a>

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@misc{jiang2026instancesplat,
  title  = {InstanceSplat: Instance-Aware Feed-Forward 3D Gaussian
            Splatting for Scene Understanding},
  author = {Minchao Jiang and Xiaoxuan Ma and Shunyu Jia and Haoru Wang
            and Zhang Liang and Wentao Zhu},
  journal = {arXiv preprint arXiv:2608.07144},
  year   = {2026}
}
```

## Acknowledgments

We thank the IGGT and AnySplat teams for their outstanding work. [IGGT](https://github.com/lifuguan/IGGT_official) · [AnySplat](https://github.com/OpenRobotLab/AnySplat)
