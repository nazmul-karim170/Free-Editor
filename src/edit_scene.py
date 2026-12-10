"""Free-Editor inference: edit ONE view of a scene, render the edit at novel views.

Example (NeRF-Synthetic layout):
    python src/edit_scene.py --config src/configs/fed_nerf_synthetic.txt \
        --ckpt_path out/fed_nerf_synthetic/model_006000.pth \
        --datadir data --scene lego --start_view_id 0 \
        --prompt "a lego bulldozer in Vincent van Gogh painting style" \
        --out_dir outputs/lego_vangogh

Steps
 1. take training view ``--start_view_id`` of the scene as the starting view I_0;
 2. edit it with the 2D editor (``--editor sd15`` = the backbone used by
    ``fedit/dataset_creation.py``; ``--editor flux2-klein`` = optional modern backbone),
    or load an already edited image with ``--start_view_image``;
 3. for every test pose, pick the ``num_source_views`` nearest *unedited* training views
    and render the edited target view with the generalised model (no per-scene training).
"""
import os
import sys
import json
import time

import imageio
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
from fedit.model import FEDITModel  # noqa: E402
from fedit.projection import Projector  # noqa: E402
from fedit.render_image import render_single_image  # noqa: E402
from fedit.sample_ray import RaySamplerSingleImage  # noqa: E402
from fedit.data_loaders.nerf_synthetic import read_cameras  # noqa: E402
from fedit.data_loaders.data_utils import get_nearest_pose_ids  # noqa: E402


def load_rgb(path):
    img = imageio.imread(path).astype(np.float32) / 255.0
    if img.shape[-1] == 4:  # NeRF-Synthetic: composite on white, as in the loaders
        img = img[..., [-1]] * img[..., :3] + 1 - img[..., [-1]]
    return img[..., :3]


def camera_vec(h, w, intrinsics, pose):
    return np.concatenate(([h, w], intrinsics.flatten(), pose.flatten())).astype(np.float32)


def edit_start_view(image, prompt, editor, device, steps, guidance, seed):
    from fedit import dataset_creation as dc  # loads the same editor code as dataset generation

    if editor == "sd15":
        pipe = dc.initialize_stable_diffusion(device=device)
    else:
        from fedit.modern_editor import initialize_modern_editor
        pipe = initialize_modern_editor(editor, device=device)
    torch.manual_seed(seed)
    return dc.edit_image_with_prompt(pipe, image, prompt, num_inference_steps=steps, guidance_scale=guidance)


def main():
    parser = config.config_parser()
    parser.add_argument("--scene", type=str, required=True, help="scene folder name under <datadir>/nerf_synthetic")
    parser.add_argument("--start_view_id", type=int, default=0, help="index of the training view to edit")
    parser.add_argument("--start_view_image", type=str, default=None, help="already edited starting view (skips 2D editing)")
    parser.add_argument("--prompt", type=str, default=None, help="text prompt for the 2D editor")
    parser.add_argument("--editor", type=str, default="sd15", choices=["sd15", "flux2-klein"])
    parser.add_argument("--editor_device", type=str, default="cuda:0")
    parser.add_argument("--edit_steps", type=int, default=50)
    parser.add_argument("--edit_guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--num_views", type=int, default=8, help="number of target poses to render (evenly spaced)")
    parser.add_argument("--out_dir", type=str, default="outputs/edit_scene")
    args = parser.parse_args()

    device = "cuda:{}".format(args.local_rank)
    os.makedirs(args.out_dir, exist_ok=True)
    root = os.path.join(args.datadir or os.path.join(args.rootdir, "../../../data"), "nerf_synthetic", args.scene)

    train_files, train_K, train_poses = read_cameras(os.path.join(root, "transforms_train.json"))
    tgt_files, tgt_K, tgt_poses = read_cameras(os.path.join(root, f"transforms_{args.split}.json"))

    # 1-2. starting view
    start_rgb = load_rgb(train_files[args.start_view_id])
    H, W = start_rgb.shape[:2]
    t0 = time.time()
    if args.start_view_image:
        edited = Image.open(args.start_view_image).convert("RGB").resize((W, H))
    else:
        assert args.prompt, "--prompt is required when --start_view_image is not given"
        pil = Image.fromarray((255 * start_rgb).astype(np.uint8))
        edited = edit_start_view(pil, args.prompt, args.editor, args.editor_device,
                                 args.edit_steps, args.edit_guidance, args.seed).resize((W, H))
    t_edit = time.time() - t0
    Image.fromarray((255 * start_rgb).astype(np.uint8)).save(os.path.join(args.out_dir, "start_view_original.png"))
    edited.save(os.path.join(args.out_dir, "start_view_edited.png"))
    start_edit = np.asarray(edited).astype(np.float32) / 255.0
    start_cam = camera_vec(H, W, train_K[args.start_view_id], train_poses[args.start_view_id])

    # 3. render novel views
    args.no_reload = False
    model = FEDITModel(args, load_opt=False, load_scheduler=False)
    model.switch_to_eval()
    projector = Projector(device=device)
    ids = np.linspace(0, len(tgt_files) - 1, args.num_views).round().astype(int)
    frames, t_render = [], 0.0
    for k, idx in enumerate(ids):
        near = get_nearest_pose_ids(tgt_poses[idx], train_poses, args.num_source_views + 1,
                                    tar_id=-1, angular_dist_method="vector")
        near = [i for i in near if i != args.start_view_id][: args.num_source_views]
        src_rgbs = [start_edit] + [load_rgb(train_files[i]) for i in near]
        src_cams = [start_cam] + [camera_vec(H, W, train_K[i], train_poses[i]) for i in near]
        data = {
            "rgb": torch.from_numpy(load_rgb(tgt_files[idx]))[None],
            "camera": torch.from_numpy(camera_vec(H, W, tgt_K[idx], tgt_poses[idx]))[None],
            "rgb_path": [tgt_files[idx]],
            "src_rgbs": torch.from_numpy(np.stack(src_rgbs))[None],
            "src_cameras": torch.from_numpy(np.stack(src_cams))[None],
            "depth_range": torch.tensor([[2.0, 6.0]]),
        }
        t1 = time.time()
        with torch.no_grad():
            sampler = RaySamplerSingleImage(data, device, render_stride=args.render_stride)
            batch = sampler.get_all()
            featmaps = model.feature_net(batch["src_rgbs"].squeeze(0).permute(0, 3, 1, 2))
            ret = render_single_image(sampler, batch, model, projector, chunk_size=args.chunk_size,
                                      N_samples=args.N_samples, inv_uniform=args.inv_uniform, det=True,
                                      N_importance=args.N_importance, white_bkgd=args.white_bkgd,
                                      render_stride=args.render_stride, featmaps=featmaps,
                                      ret_alpha=args.N_importance > 0, single_net=args.single_net)
        torch.cuda.synchronize()
        t_render += time.time() - t1
        out = ret["outputs_fine"] if ret["outputs_fine"] is not None else ret["outputs_coarse"]
        rgb = (255 * out["rgb"].clamp(0, 1).cpu().numpy()).astype(np.uint8)
        imageio.imwrite(os.path.join(args.out_dir, f"view_{k:03d}.png"), rgb)
        frames.append(rgb)
        print(f"rendered view {k + 1}/{len(ids)} (pose {idx})")
    imageio.mimsave(os.path.join(args.out_dir, "edited_views.mp4"), frames, fps=4)
    timing = {"edit_seconds": t_edit, "render_seconds": t_render, "views": len(ids),
              "render_stride": args.render_stride}
    json.dump(timing, open(os.path.join(args.out_dir, "timing.json"), "w"), indent=2)
    print(timing)


if __name__ == "__main__":
    main()
