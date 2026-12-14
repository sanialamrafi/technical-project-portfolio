# Texture-Preserving Virtual Try-On on Alibaba Cloud PAI-DSW

An academic reproduction of **TPD (Texture-Preserving Diffusion Models for High-Fidelity Virtual Try-On)** on Alibaba Cloud PAI-DSW. The project used the released 240-epoch checkpoint with the VITON-HD dataset and ran unpaired inference on an NVIDIA A10 GPU.

> **Scope:** This is a cloud setup and inference reproduction using a pretrained model. It does not claim that I trained the TPD model or created the VITON-HD dataset.

## Project overview

| | |
|---|---|
| Task | Transfer a target garment onto a person image while preserving garment appearance |
| Model | TPD, a diffusion-based virtual try-on research model |
| Dataset | VITON-HD |
| Platform | Alibaba Cloud PAI-DSW, Hangzhou region |
| Compute | NVIDIA A10 GPU |
| Run | Unpaired inference using `TPD_240epochs.ckpt` |
| Reported outcome | Inference reached 100% of the test dataset and saved output samples |

## How the pipeline works

```text
Person image + target garment
             ↓
VITON-HD prepared inputs (agnostic representation, pose and garment data)
             ↓
Pretrained TPD two-stage inference
             ↓
Generated virtual try-on result
```

The goal of TPD is to preserve fine clothing details, including texture and patterns, as the target garment is synthesized on the person image. The examples below are sample outputs from the documented cloud run; they are qualitative examples, not a benchmark comparison.

## Selected output examples

Each grid shows input/prepared views and generated try-on results from the VITON-HD test set.

### Patterned garment

![TPD patterned garment try-on sample](assets/patterned-garment-result.jpg)

### Polka-dot garment

![TPD polka-dot garment try-on sample](assets/polka-dot-garment-result.jpg)

### White graphic tee

![TPD white tee try-on sample](assets/white-tee-result.jpg)

## My work

- Prepared the TPD environment on an Alibaba Cloud PAI-DSW Linux GPU instance.
- Placed the released TPD checkpoint and VITON-HD data in the repository's expected directory structure.
- Adapted inference for the available A10 instance by selecting GPU `0` and reducing batch size to `1`.
- Ran the unpaired inference workflow and retrieved representative output grids from the cloud workspace.
- Documented the setup, troubleshooting, output location, and limitations in an experimental report.

## Reproducing the run

This project used the upstream TPD implementation. Follow its README for environment setup, checkpoint preparation, and VITON-HD directory requirements. For the documented PAI-DSW run, the inference script was adjusted to use the available GPU (`CUDA_VISIBLE_DEVICES=0`) and batch size `1`.

At a high level:

1. Clone the [TPD repository](https://github.com/Gal4way/TPD).
2. Create the Conda environment from `environment.yml`.
3. Place `TPD_240epochs.ckpt` under `checkpoints/release/`.
4. Prepare VITON-HD under `datasets/VITONHD/` with the required `train`, `test`, and `validation` folders.
5. Configure the available GPU and batch size, then run the unpaired inference command in `commands/inference.sh`.

The full dataset and cloud inference logs are not included in this portfolio repository. The final report records the cloud output path as:

```text
inference_logs/VITONHD/
└── VITONHD_release_input_person_combine_garment_240epochs_unpaired/
    └── 2026-06-29T13-17-33/second_stage
```

Cloud GPU availability, quotas, package compatibility, and runtime can vary. The values above describe this recorded run and may need adjustment on another instance.

## Tools and concepts

`Python` · `PyTorch` · `Conda` · `Diffusion models` · `Computer vision` · `Alibaba Cloud PAI-DSW` · `GPU inference` · `Linux`

## Limitations

- This is a reproduction of inference using a released pretrained checkpoint, not a new model-training result.
- The report confirms completion of the inference loop; the selected images are illustrative examples and do not establish performance across populations, garments, or real-world photographs.
- The full dataset, checkpoint, and full cloud logs are intentionally not bundled here.

## Attribution and license notes

- **TPD:** Research method and implementation by the TPD authors. The upstream repository states that the project is for non-commercial use; contact the authors for commercial licensing. See the [TPD repository and copyright notice](https://github.com/Gal4way/TPD).
- **VITON-HD:** Dataset by Choi et al. The authors describe it as collected for research purposes. The dataset repository provides a [CC BY-NC 4.0 license](https://github.com/shadow2496/VITON-HD/blob/main/LICENSE) and [dataset information](https://github.com/shadow2496/VITON-HD#dataset). The images shown here are derived from its test data and are included with attribution for this non-commercial project showcase.
- This portfolio does not relicense the TPD code, checkpoint, or VITON-HD data. Check the original terms before reusing any code, weights, dataset images, or generated samples, especially for commercial purposes.

## References

1. Xu Yang, Changxing Ding, Zhibin Hong, Junhao Huang, Jin Tao, and Xiangmin Xu. “Texture-Preserving Diffusion Models for High-Fidelity Virtual Try-On.” CVPR 2024. [Paper](https://arxiv.org/abs/2404.01089) · [Implementation](https://github.com/Gal4way/TPD)
2. Han Yang et al. “VITON-HD: High-Resolution Virtual Try-On via Misalignment-Aware Normalization.” CVPR 2021. [Paper](https://arxiv.org/abs/2103.16874) · [Dataset and implementation](https://github.com/shadow2496/VITON-HD)


