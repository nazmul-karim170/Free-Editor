<h1 align="center">Free-Editor: Zero-shot Text-driven 3D Scene Editing</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2312.13663"><img src="https://img.shields.io/badge/ECCV-2024-1f6feb.svg" alt="ECCV 2024"></a>
  <a href="https://arxiv.org/abs/2312.13663"><img src="https://img.shields.io/badge/arXiv-2312.13663-b31b1b.svg" alt="arXiv"></a>
  <a href="https://free-editor.github.io/"><img src="https://img.shields.io/badge/Project-Page-2ea44f.svg" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT"></a>
</p>

<p align="center">
Nazmul Karim*, Hasan Iqbal*, Umar Khalid*, Chen Chen, Jing Hua<br>
<sub>* equal contribution · University of Central Florida · Wayne State University</sub>
</p>

<p align="center"><a href="https://arxiv.org/abs/2312.13663">Paper</a> · <a href="https://free-editor.github.io/">Project page</a></p>

<p align="center"><img src="assets/Top_teaser.png" width="95%" alt="Free-Editor teaser"></p>

## TL;DR

Free-Editor edits a 3D scene **without re-training** for each scene or each edit, and it **edits only one view**.

1. A single *starting view* is edited with a text-to-image editor.
2. A *generalised NeRF* renders any novel view, conditioned on that edited view and M unedited source views.
3. An **Edit Transformer** carries the style from the starting view into the source-view features: self-view attention for intra-view consistency and cross-view attention for style transfer. GNT-style view and ray transformers then render the target pixel.

Because only one view is edited, multi-view style inconsistency cannot arise. An edit takes about 3 minutes instead of about 70 minutes for re-training methods (paper, Table 6).

## Method

<p align="center"><img src="assets/Main_teaser.png" width="95%" alt="Free-Editor overview (paper figure)"></p>

```mermaid
flowchart LR
  subgraph Train["Training (once, across scenes)"]
    D[Multi-view scenes] --> P[Pick target view + pool of nearby views]
    P --> E2["2D editor edits starting view I0 and target view It<br/>(BLIP caption -> prompt; CLIP filtering)"]
    E2 --> G["Generalised NeRF G: Edit Transformer + view/ray transformers"]
    P --> G
    G -->|render It, MSE vs edited It| L[Loss]
  end
  subgraph Test["Inference (new scene, zero-shot)"]
    S[Choose starting view I0] --> T["Edit I0 with text prompt"]
    T --> R["G(edited I0, M unedited source views, target pose)"]
    R --> V[Edited novel views]
  end
```

## Results (copied from the paper)

All numbers below are copied verbatim from the arXiv version of the paper (2312.13663). They were **not** reproduced in this repository; see the next section for what was run.

**Table 2. 3D scene editing on LLFF.**

| Metric | C-NeRF | NeRF-Art | IN2N | DreamEditor | Ours |
|---|---|---|---|---|---|
| Edit PSNR | 22.15 | 20.89 | 22.26 | 22.34 | **22.47** |
| CTDS | 0.2375 | 0.2503 | **0.2804** | 0.2788 | 0.2601 |
| CDC | 0.9672 | 0.9751 | **0.9882** | 0.9850 | 0.9781 |

**Table 3. PSNR against generalised NeRFs (LLFF-E = edited LLFF).**

| Method | LLFF | LLFF-E |
|---|---|---|
| PixelNeRF | 18.66 | 11.03 |
| MVSNeRF | 21.18 | 16.74 |
| IBRNet | 25.17 | 19.05 |
| Neuray | 25.35 | 18.31 |
| GeoNeRF | 25.44 | 18.98 |
| Free-Editor (Ours) | 24.61 | **22.47** |

**Table 6. Runtime (2 scenes × 10 edits, averaged).**

| Method | PSNR (dB) | Edit-time (mins.) | Time Complexity | Space Complexity |
|---|---|---|---|---|
| Clip-NeRF | 21.15 | 1034.2 | O(n) | O(n) |
| NeRF-Art | 21.64 | 780.6 | O(n) | O(n) |
| Instruct-N2N | 22.98 | 62.1 | O(n) | O(n) |
| DreamEditor | 23.18 | 70.5 | O(n) | O(n) |
| Ours | 23.06 | 3.2 | O(n) | O(1) |

Table 4 (number of source views M) and Table 5 (loss ablation) are in the paper.

<p align="center"><img src="assets/Comparison.png" width="95%" alt="Qualitative comparison (paper figure)"></p>

## What was run in this repository (and what was not)

**The paper's numbers were not reproduced.** The paper's model is trained on five multi-view datasets (Google Scanned Objects, NerfStudio, Spaces, IBRNet-collected, RealEstate10K) and evaluated on LLFF/IN2N scenes. No trained checkpoint and no list of the evaluation prompts are released, and the released code did not run (see "Code status"). The LLFF numbers in Tables 2, 3 and 6 therefore cannot be checked here.

What *was* run end to end, on one RTX A6000 shared with other jobs:

1. **Edited-pair generation** with the original backbone (SD v1.5 img2img, `--fix-image-cast`, seed 0) on 7 NeRF-Synthetic scenes. This produced 206 pairs. 8 pairs in the training scenes were all-black (SD safety checker) and were skipped.
2. **Training** with `configs/fed_nerf_synthetic.txt` on 6 scenes for **6,000 iterations** (`N_rand 384`, about 0.9 s/iter). The paper trains for 250k iterations on far more data.
3. **Evaluation** on the 32 held-out `lego` pairs (`src/eval_edit.py`, render stride 4) and a demo edit with `src/edit_scene.py`.

| Backbone used for pairs + starting view | Train pairs | Edit PSNR ↑ | CTDS ↑ | CDC ↑ |
|---|---|---|---|---|
| SD v1.5 img2img (original code, default) | 166 | 14.16 | 0.0308 | 0.7538 |
| FLUX.2 [klein] 4B (optional modern backbone, **not the paper's method**) | 153 | 15.98 | 0.0425 | 0.7452 |

These numbers come from a 6k-iteration model on NeRF-Synthetic with our metric implementation (Edit PSNR against the 2D-edited target view; CTDS and CDC with CLIP ViT-L/14). They are **not comparable** to the paper's LLFF tables. They only show that the pipeline runs end to end and how the two backbones compare under identical settings.

Runtime of `edit_scene.py` on `lego`:

| Backbone | 2D edit of the starting view (incl. model loading) | Rendering, 8 views at 400×400 |
|---|---|---|
| SD v1.5 | 11.0 s | 419 s |
| FLUX.2 [klein] 4B | 8.0 s | 419 s |

Stand-alone 2D edit times: about 7.7 s per 800×800 image for SD v1.5 (40 steps) and about 3.4 s for klein (4 steps); details in [docs/BACKBONES.md](docs/BACKBONES.md).

<p align="center"><img src="docs/assets/lego_demo_backbones.jpg" width="100%" alt="lego demo with both backbones"></p>

With this little training, the renders are blurry and transfer only the colour palette of the edit. A converged model needs the paper-scale training described above. Note also that SD v1.5 img2img at strength 0.8 often changes the object's geometry (top row), whereas the instruction editor keeps the geometry.

## Installation

Tested in a fresh conda environment on an RTX A6000 (driver 570, CUDA 12.8).

```bash
conda create -n fedit python=3.9 -y && conda activate fedit
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

The optional modern editing backbone needs a newer diffusers, so it uses a second environment (see [docs/BACKBONES.md](docs/BACKBONES.md)):

```bash
conda create -n fedit-modern python=3.10 -y && conda activate fedit-modern
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-modern.txt
```

Models download automatically from the Hugging Face Hub on first use: `stable-diffusion-v1-5/stable-diffusion-v1-5` (fp16), `Salesforce/blip-image-captioning-base`, CLIP ViT-L/14 (saved as `./ViT-L-14.pt`) and, optionally, `black-forest-labs/FLUX.2-klein-4B`.

## Data

The data loaders expect `<datadir>/<dataset>/...`. NeRF-Synthetic is the quickest way to start:

```bash
mkdir -p data && cd data
# NeRF-Synthetic (Blender) scenes from the original NeRF release (nerf_synthetic.zip)
unzip nerf_synthetic.zip            # -> data/nerf_synthetic/{chair,drums,hotdog,lego,materials,mic,ship,...}
cd ..
```

The paper trains on Google Scanned Objects, NerfStudio, Spaces, IBRNet-collected and RealEstate10K, and evaluates on IN2N, NeRF-Synthetic and LLFF scenes. Mirrors used during development:
[RealEstate10K subset / DeepVoxels](https://huggingface.co/datasets/yangtaointernship/RealEstate10K-subset/tree/main),
[Shiny](https://nex-mpi.github.io/),
[Spaces](https://github.com/augmentedperception/spaces_dataset).

## Usage

### 1. Generate edited training pairs

```bash
python src/fedit/dataset_creation.py --datadir data --datasets nerf_synthetic \
    --max-scenes -1 --num-edits 2 --num-startview 15 --fix-image-cast --seed 0 \
    --sd-device cuda:0 --aux-device cuda:0
```

For each scene this writes `<scene>_edited/{s_view,t_view}*.jpg` and appends one record per pair to `<scene>/<scene>_edited_metadata.pkl`.

* `--fix-image-cast` is recommended. The original code computed `255*x.astype(uint8)`, which turns the views given to the editor into near-binary images ([figure](docs/assets/image_cast_fix.png)). The flag is opt-in so that default outputs stay bit-identical to the original code.
* `--editor flux2-klein` selects the optional modern backbone. Run it in the `fedit-modern` environment.

### 2. Train the generalised editor

```bash
cd src
python train.py --config configs/fed_nerf_synthetic.txt --datadir ../data --N_rand 384 --n_iters 6000
```

`configs/fed_nerf_synthetic.txt` trains on 6 NeRF-Synthetic scenes and holds out `lego`. `configs/fed_full.txt` and `configs/fed_generation.txt` are the multi-dataset settings of the paper. They need all the datasets above and only the NeRF-Synthetic loader has been updated for edited pairs (see "Code status").

### 3. Edit a new scene (zero-shot) — quick demo

```bash
python src/edit_scene.py --config src/configs/fed_nerf_synthetic.txt \
    --ckpt_path src/out/fed_nerf_synthetic/model_006000.pth --datadir data \
    --scene lego --start_view_id 0 --prompt "a lego bulldozer in Vincent van Gogh painting style" \
    --num_views 8 --render_stride 2 --out_dir outputs/lego_vangogh
```

This writes `start_view_original.png`, `start_view_edited.png`, the rendered `view_*.png`, `edited_views.mp4` and `timing.json`. If you pass an already edited image with `--start_view_image`, it must be an edit of training view `--start_view_id`.

### 4. Evaluate

```bash
python src/eval_edit.py --config src/configs/fed_nerf_synthetic.txt \
    --ckpt_path src/out/fed_nerf_synthetic/model_006000.pth --datadir data \
    --eval_scenes lego --render_stride 4 --out_json outputs/eval_lego.json
```

This reports Edit PSNR (render vs. the 2D-edited target view), CTDS and CDC (CLIP ViT-L/14 directional metrics).

## Code status and changes made for this release

* **Fixed crashes.** Training, rendering and evaluation did not run before this release:
  * stale `gnt` imports;
  * the Edit Transformer appended a Python list to an `nn.ModuleList`, and its loop variable shadowed the depth index;
  * the ResUNet default encoder did not match its block type;
  * the NeRF-Synthetic training loader had several bugs: `str.joinpath`, an undefined `src_rgb`, `__len__` returning 0, and only the first pickle record being read;
  * the metadata pointed to `t_view_*.jpg` while the files are saved as `t_view*.jpg`;
  * float images were passed to `imageio.imwrite`.
* **Edit Transformer.** The released layer could not run (shape mismatch between source-view queries and the starting-view key). In this release, each source-view token attends to {starting-view token (cross-view), itself (self-view)}, and the view transformer then aggregates the source views. This follows the paper's description but may differ from the authors' internal implementation.
* **Not implemented in the released code:** the paper's L_con, L_self and entropy losses (Eq. 11-14). `fedit/criterion.py` uses only the MSE term.
* **Usability.** `dataset_creation.py` gained CLI options (`--datadir`, `--datasets`, `--scenes`, `--max-scenes`, `--seed`, devices, `--editor`, `--fix-image-cast`). Its two argument parsers no longer reject each other's options, and its outputs with default options are bit-identical to the original script (checked with SHA-256 on generated images, see the PR).
* New: `src/edit_scene.py` (inference CLI), `src/eval_edit.py` (metrics), `src/configs/fed_nerf_synthetic.txt`, `src/fedit/modern_editor.py`, pinned `requirements*.txt`.

## Repository structure

```
src/
  fedit/dataset_creation.py      edited-pair generation (BLIP caption -> prompt -> 2D edit -> CLIP filter)
  fedit/modern_editor.py         optional FLUX.2 [klein] backbone
  fedit/transformer_network.py   Edit Transformer + view / ray transformers
  fedit/data_loaders/            training loaders (nerf_synthetic reads the edited pairs)
  fedit/data_loaders_gen/        loaders used for pair generation
  train.py  eval.py  render.py   GNT-style training / evaluation / rendering
  edit_scene.py  eval_edit.py    inference CLI and edit metrics
  configs/                       experiment configs
docs/BACKBONES.md                2D editing backbone survey and choice
assets/                          paper figures
```

## Citation

```bibtex
@inproceedings{karim2024freeeditor,
  title     = {Free-Editor: Zero-shot Text-driven 3D Scene Editing},
  author    = {Karim, Nazmul and Iqbal, Hasan and Khalid, Umar and Chen, Chen and Hua, Jing},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024}
}
```

## Acknowledgements

Built on [GNT](https://github.com/VITA-Group/GNT) and [IBRNet](https://github.com/googleinterns/IBRNet), with [InstructPix2Pix](https://github.com/timothybrooks/instruct-pix2pix), [Instruct-NeRF2NeRF](https://github.com/ayaanzhaque/instruct-nerf2nerf), [Diffusers](https://github.com/huggingface/diffusers), [BLIP](https://github.com/salesforce/BLIP), [CLIP](https://github.com/openai/CLIP) and, for the optional backbone, [FLUX.2 [klein]](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B).

## License

MIT, see [`LICENSE`](LICENSE). `src/` contains code derived from GNT, whose MIT licence is kept in [`src/LICENSE`](src/LICENSE). The model weights used here keep their own licences: Stable Diffusion v1.5 under CreativeML Open RAIL-M, FLUX.2 [klein] 4B under Apache-2.0, and BLIP and CLIP under their respective licences.
