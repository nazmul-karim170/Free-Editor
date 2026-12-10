# 2D editing backbones for Free-Editor

Free-Editor edits **one** starting view with a 2D image editor, then propagates the edit to novel views with its generalised NeRF. The 2D editor is used in two places:

1. **Training-data generation** (`src/fedit/dataset_creation.py`), to edit (starting view, target view) pairs;
2. **Inference** (`src/edit_scene.py`), to edit the starting view of a new scene.

The paper's default backbone stays the default (`--editor sd15`), so the paper-faithful path is unchanged. A modern backbone can be selected with `--editor flux2-klein`. It is a **new variant of Free-Editor and not the paper's method**: numbers obtained with it must not be reported as paper results.

## What the original code uses

| | Paper text (Sec. 3, "Training Data Generation") | Released code (`dataset_creation.py`) |
|---|---|---|
| Captioner | BLIP | BLIP (`Salesforce/blip-image-captioning-base`) |
| 2D editor | InstructPix2Pix (IP2P) | Stable Diffusion v1.5 img2img (`stable_diffusion_mega` community pipeline, UniPC, strength 0.8, 50 steps, CFG in [6, 10]); the IP2P path is present but commented out |
| Filtering | CLIP consistency between edited views | CLIP (ViT-L/14) text, image and directional thresholds |

## Candidates considered (image editors released Dec 2025 - Dec 2026, open weights)

| Model | Released | Size | Licence | Notes | Source |
|---|---|---|---|---|---|
| **FLUX.2 [klein] 4B** | Jan 15, 2026 | 4B (+ Qwen3 text encoder) | **Apache-2.0** | One checkpoint for text-to-image, image editing and multi-reference; step-distilled (4 steps); BFL quotes sub-second generation/editing on modern GPUs | [model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [VentureBeat](https://venturebeat.com/technology/black-forest-labs-launches-open-source-flux-2-klein-to-generate-ai-images-in) |
| FLUX.2 [klein] 9B | Jan 2026 | 9B | non-commercial | Higher capacity than 4B; licence blocks unrestricted reuse | [model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (licence note) |
| Qwen-Image-Edit-2511 | Dec 2025 | ~20B MMDiT | Apache-2.0 | Improved consistency over 2509; the Qwen-Image-Edit family is a leading open-source editor in a 2026 study of 29 editors ([arXiv 2605.13062](https://arxiv.org/pdf/2605.13062)); much heavier (multi-GPU or offloading on 48 GB) | [model card](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) |
| LongCat-Image (edit variant) | Dec 2025 | - | see card | Technical report covers generation and editing; not evaluated here | [tech report](https://arxiv.org/pdf/2512.07584) |
| Newer research editors (e.g. Boogu-Image, WeLM-Image, 2026) | 2026 | various | various | Report top open-source GEdit / ImgEdit scores; not available as drop-in diffusers pipelines at the time of writing | [Boogu](https://arxiv.org/pdf/2607.13125), [WeLM-Image](https://arxiv.org/pdf/2611.07392) |

Benchmarks: GEdit-Bench and ImgEdit-Bench ([ImgEdit](https://arxiv.org/abs/2505.20275)) are the common editing benchmarks. Both rely on VLM judges, and some 2026 papers ([e.g.](https://arxiv.org/html/2603.28547)) caution against using them as the main ranking. We did not find GEdit or ImgEdit scores for FLUX.2 [klein] 4B published by its authors. The choice below therefore rests on licence, speed and memory measured on our hardware, plus qualitative edit fidelity, not on a leaderboard position.

## Choice: FLUX.2 [klein] 4B

* **Licence:** Apache-2.0, compatible with this MIT repository. The larger klein 9B and FLUX.2 [dev] are non-commercial.
* **Speed:** step-distilled, 4 sampling steps. Free-Editor edits only one view per scene, so 2D editing time matters mostly for dataset generation, where thousands of pairs are edited.
* **Memory:** fits next to the rest of the pipeline on a single 48 GB GPU, which Qwen-Image-Edit (~20B) does not do comfortably.
* **Diffusers support:** `Flux2KleinPipeline`, diffusers >= 0.37.

## Measured on one RTX A6000 (48 GB)

The GPUs were shared with other jobs, so the timings are indicative.

| Backbone | Steps | Resolution | Time / edited image | Peak VRAM (editor) | Measured in |
|---|---|---|---|---|---|
| SD v1.5 img2img (original) | 40 of 50 (strength 0.8) | 800×800 | ≈ 7.7 s (5.2 it/s) | - | `dataset_creation.py` log |
| FLUX.2 [klein] 4B (modern) | 4 | 800×800 | ≈ 3.4 s | 17.6 GB (bf16) | stand-alone test, 3 edits |

The end-to-end comparison of Free-Editor trained on the two kinds of edit pairs is reported in the main README ("Original vs. modern backbone").

## How the modern backbone is wired

`src/fedit/modern_editor.py` exposes the `img2img(prompt, image, ...)` call that `edit_image_with_prompt` expects. The editing prompt produced by `dataset_creation.py` (for example "*<caption>* in Fauvism style") is wrapped as an instruction:

> Edit this image so that it shows: *<prompt>*. Keep the object's shape, pose, the camera viewpoint and the background unchanged.

Use a separate environment (`requirements-modern.txt`):

```bash
python src/fedit/dataset_creation.py --editor flux2-klein --datadir data --datasets nerf_synthetic \
       --max-scenes -1 --fix-image-cast --sd-device cuda:0 --aux-device cuda:0
python src/edit_scene.py ... --editor flux2-klein
```
