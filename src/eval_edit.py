"""Evaluate a Free-Editor checkpoint on held-out edit pairs produced by fedit/dataset_creation.py.

For every (edited starting view, edited target view) pair of the evaluation scene(s) the
target view is rendered from the edited starting view + the M nearest unedited source
views, and we report
  * Edit PSNR  - PSNR between the rendered edited target view and the 2D-edited target
                 view used as pseudo ground truth (the "LLFF-E"-style PSNR of the paper);
  * CTDS       - CLIP text-image directional similarity:
                 cos(E_I(render) - E_I(original target), E_T(edit prompt) - E_T(caption));
  * CDC        - CLIP directional consistency between consecutive pairs of the same edit:
                 cos(E_I(render_i) - E_I(orig_i), E_I(render_j) - E_I(orig_j)).
CLIP = ViT-L/14 (OpenAI). These are the definitions used by Instruct-NeRF2NeRF style
evaluations; numbers from this script on NeRF-Synthetic are NOT comparable to the
paper's LLFF tables.

Example:
    python src/eval_edit.py --config src/configs/fed_nerf_synthetic.txt \
        --ckpt_path out/fed_nerf_synthetic/model_006000.pth --datadir data \
        --eval_scenes lego --out_json outputs/eval_lego.json
"""
import os
import sys
import json
import pickle
from collections import defaultdict

import imageio
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fedit"))
import config  # noqa: E402
from fedit.model import FEDITModel  # noqa: E402
from fedit.projection import Projector  # noqa: E402
from fedit.render_image import render_single_image  # noqa: E402
from fedit.sample_ray import RaySamplerSingleImage  # noqa: E402
from fedit.data_loaders.nerf_synthetic import read_cameras, _to_numpy  # noqa: E402
from data_loaders_gen.metrics.clip_similarity import ClipSimilarity  # noqa: E402


def load_rgb(path):
    img = imageio.imread(path).astype(np.float32) / 255.0
    if img.shape[-1] == 4:
        img = img[..., [-1]] * img[..., :3] + 1 - img[..., [-1]]
    return img[..., :3]


def records(path):
    out = []
    with open(path, "rb") as fp:
        while True:
            try:
                out.append(pickle.load(fp))
            except EOFError:
                return out


def to_t(img, device):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(device)


def main():
    parser = config.config_parser()
    parser.add_argument("--out_json", type=str, default="eval_edit.json")
    parser.add_argument("--save_dir", type=str, default=None, help="optionally save rendered views")
    parser.add_argument("--max_pairs", type=int, default=-1)
    args = parser.parse_args()
    device = "cuda:{}".format(args.local_rank)
    torch.manual_seed(0)

    args.no_reload = False
    model = FEDITModel(args, load_opt=False, load_scheduler=False)
    model.switch_to_eval()
    projector = Projector(device=device)
    clip_sim = ClipSimilarity().to(device)
    root = os.path.join(args.datadir or os.path.join(args.rootdir, "../../../data"), "nerf_synthetic")
    s = args.render_stride
    results = []
    for scene in args.eval_scenes:
        recs = records(os.path.join(root, scene, f"{scene}_edited_metadata.pkl"))
        if args.max_pairs > 0:
            recs = recs[: args.max_pairs]
        train_files, K, P = read_cameras(os.path.join(root, scene, "transforms_train.json"))
        for k, r in enumerate(recs):
            tgt_edit = imageio.imread(os.path.join(root, r["target_view_file"])).astype(np.float32)[..., :3] / 255.0
            start_edit = imageio.imread(os.path.join(root, r["starting_view_file"])).astype(np.float32)[..., :3] / 255.0
            if tgt_edit.max() == 0 or start_edit.max() == 0:   # SD safety-checker black image: no edit to evaluate
                print(f"{scene} pair {k}: skipped (all-black edited image)")
                continue
            ids = _to_numpy(r["nearest_pose_ids"]).astype(int).reshape(-1)[: args.num_source_views]  # deterministic
            src_rgbs = [start_edit] + [load_rgb(train_files[i]) for i in ids]
            H, W = start_edit.shape[:2]
            src_cams = [_to_numpy(r["starting_camera_matrices"]).astype(np.float32)] + [
                np.concatenate(([H, W], K[i].flatten(), P[i].flatten())).astype(np.float32) for i in ids]
            data = {
                "rgb": torch.from_numpy(tgt_edit)[None],
                "camera": torch.from_numpy(_to_numpy(r["target_camera_matrices"]).astype(np.float32))[None],
                "rgb_path": [r["target_view_file"]],
                "src_rgbs": torch.from_numpy(np.stack(src_rgbs))[None],
                "src_cameras": torch.from_numpy(np.stack(src_cams))[None],
                "depth_range": torch.tensor([[2.0, 6.0]]),
            }
            with torch.no_grad():
                sampler = RaySamplerSingleImage(data, device, render_stride=s)
                batch = sampler.get_all()
                feats = model.feature_net(batch["src_rgbs"].squeeze(0).permute(0, 3, 1, 2))
                ret = render_single_image(sampler, batch, model, projector, chunk_size=args.chunk_size,
                                          N_samples=args.N_samples, inv_uniform=args.inv_uniform, det=True,
                                          N_importance=args.N_importance, white_bkgd=args.white_bkgd,
                                          render_stride=s, featmaps=feats, ret_alpha=args.N_importance > 0,
                                          single_net=args.single_net)
            out = ret["outputs_fine"] if ret["outputs_fine"] is not None else ret["outputs_coarse"]
            pred = out["rgb"].clamp(0, 1).cpu().numpy()
            gt = tgt_edit[::s, ::s]
            psnr = float(-10 * np.log10(np.mean((pred - gt) ** 2)))
            # original (unedited) target view, from the pose stored in the metadata
            tgt_pose = _to_numpy(r["target_camera_matrices"])[18:].reshape(4, 4)
            orig_id = int(np.argmin([np.abs(P[i] - tgt_pose).sum() for i in range(len(P))]))
            orig = load_rgb(train_files[orig_id])[::s, ::s]
            with torch.no_grad():
                e_pred = clip_sim.encode_image(to_t(pred, device))
                e_orig = clip_sim.encode_image(to_t(orig, device))
                prompt = r.get("editing_prompt")
                cap = r.get("caption")
                ctds = None
                if prompt and cap:
                    t = clip_sim.encode_text([prompt]) - clip_sim.encode_text([cap])
                    ctds = float(torch.nn.functional.cosine_similarity(e_pred - e_orig, t).item())
            results.append(dict(scene=scene, idx=k, prompt=prompt, edit_psnr=psnr, ctds=ctds,
                                dir=(e_pred - e_orig).cpu()))
            if args.save_dir:
                os.makedirs(args.save_dir, exist_ok=True)
                imageio.imwrite(os.path.join(args.save_dir, f"{scene}_{k:03d}_render.png"), (255 * pred).astype(np.uint8))
                imageio.imwrite(os.path.join(args.save_dir, f"{scene}_{k:03d}_pseudo_gt.png"), (255 * gt).astype(np.uint8))
            print(f"{scene} pair {k}: edit-PSNR {psnr:.2f}  CTDS {ctds}")

    # CDC over consecutive pairs that share the same edit prompt
    groups = defaultdict(list)
    for r in results:
        groups[(r["scene"], r["prompt"])].append(r["dir"])
    cdc = []
    for dirs in groups.values():
        for a, b in zip(dirs[:-1], dirs[1:]):
            cdc.append(float(torch.nn.functional.cosine_similarity(a, b).item()))
    ctds_vals = [r["ctds"] for r in results if r["ctds"] is not None]
    summary = dict(
        ckpt=args.ckpt_path, scenes=args.eval_scenes, pairs=len(results), render_stride=s,
        edit_psnr=float(np.mean([r["edit_psnr"] for r in results])),
        ctds=float(np.mean(ctds_vals)) if ctds_vals else None,
        cdc=float(np.mean(cdc)) if cdc else None,
        per_pair=[{k: v for k, v in r.items() if k != "dir"} for r in results],
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    json.dump(summary, open(args.out_json, "w"), indent=2)
    print({k: summary[k] for k in ["pairs", "edit_psnr", "ctds", "cdc"]})


if __name__ == "__main__":
    main()
