import os
import numpy as np
import imageio
import torch
from torch.utils.data import Dataset
import sys
import json
import pickle 

sys.path.append("../")
from .data_utils import rectify_inplane_rotation, get_nearest_pose_ids


def read_cameras(pose_file):
    basedir = os.path.dirname(pose_file)
    with open(pose_file, "r") as fp:
        meta = json.load(fp)

    camera_angle_x = float(meta["camera_angle_x"])
    rgb_files = []
    c2w_mats = []

    img = imageio.imread(os.path.join(basedir, meta["frames"][0]["file_path"] + ".png"))
    H, W = img.shape[:2]
    focal = 0.5 * W / np.tan(0.5 * camera_angle_x)
    intrinsics = get_intrinsics_from_hwf(H, W, focal)

    for i, frame in enumerate(meta["frames"]):
        rgb_file = os.path.join(basedir, meta["frames"][i]["file_path"][2:] + ".png")
        rgb_files.append(rgb_file)
        c2w = np.array(frame["transform_matrix"])
        w2c_blender = np.linalg.inv(c2w)
        w2c_opencv = w2c_blender
        w2c_opencv[1:3] *= -1
        c2w_opencv = np.linalg.inv(w2c_opencv)
        c2w_mats.append(c2w_opencv)
    c2w_mats = np.array(c2w_mats)
    return rgb_files, np.array([intrinsics] * len(meta["frames"])), c2w_mats


def get_intrinsics_from_hwf(h, w, focal):
    return np.array(
        [[focal, 0, 1.0 * w / 2, 0], [0, focal, 1.0 * h / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    )


def _load_pickle_records(path):
    """dataset_creation.py appends one pickle record per edited pair to the same file."""
    records = []
    with open(path, "rb") as fp:
        while True:
            try:
                records.append(pickle.load(fp))
            except EOFError:
                break
    return records


def _to_numpy(x):
    if torch.is_tensor(x):
        x = x.cpu().numpy()
    x = np.asarray(x)
    # dataset_creation.py stores batched tensors (leading batch dim of 1)
    return x[0] if x.ndim > 1 and x.shape[0] == 1 else x


class NerfSyntheticDataset(Dataset):
    """Training/validation pairs produced by src/fedit/dataset_creation.py.

    Each item = (edited starting view + M unedited source views) -> edited target view.
    The edited starting view is always placed first in ``src_rgbs`` because the Edit
    Transformer (fedit/transformer_network.py) reads the starting view at index 0.
    """

    def __init__(
        self,
        args,
        mode,
        # scenes=('chair', 'drum', 'lego', 'hotdog', 'materials', 'mic', 'ship'),
        scenes=(),
        **kwargs
    ):
        if getattr(args, "datadir", None):
            self.folder_path = os.path.join(args.datadir, "nerf_synthetic")
        else:
            self.folder_path = os.path.join(args.rootdir, "../../../data/nerf_synthetic/")
        self.rectify_inplane_rotation = args.rectify_inplane_rotation
        if mode == "validation":
            mode = "val"
        assert mode in ["train", "val", "test"]
        self.mode = mode  # train / test / val
        self.num_source_views = args.num_source_views
        self.testskip = args.testskip

        all_scenes = ("chair", "drums", "lego", "hotdog", "materials", "mic", "ship")
        if len(scenes) > 0:
            if isinstance(scenes, str):
                scenes = [scenes]
        else:
            scenes = all_scenes

        print("loading {} for {}".format(scenes, mode))
        self.metadata = []
        self._cameras = {}
        for scene in scenes:
            meta_file = os.path.join(self.folder_path, scene, f"{scene}_edited_metadata.pkl")
            if not os.path.isfile(meta_file):
                print(f"[nerf_synthetic] no edited metadata for scene '{scene}' ({meta_file}); "
                      "run src/fedit/dataset_creation.py first. Skipping.")
                continue
            self.metadata.extend(_load_pickle_records(meta_file))
        ## The SD safety checker returns all-black images for flagged edits; such pairs carry no
        ## edit signal and made training diverge (NaN), so they are skipped.
        kept = []
        for r in self.metadata:
            ims = [imageio.imread(os.path.join(self.folder_path, r[k])) for k in ("starting_view_file", "target_view_file")]
            if all(im.max() > 0 for im in ims):
                kept.append(r)
        if len(kept) < len(self.metadata):
            print(f"[nerf_synthetic] skipped {len(self.metadata) - len(kept)} pair(s) with an all-black edited image")
        self.metadata = kept
        if len(self.metadata) == 0:
            raise RuntimeError(f"No edited training pairs found under {self.folder_path}")

    def __len__(self):
        return len(self.metadata)

    def _train_cameras(self, scene_name):
        if scene_name not in self._cameras:
            pose_file = os.path.join(self.folder_path, scene_name, "transforms_train.json")
            self._cameras[scene_name] = read_cameras(pose_file)
        return self._cameras[scene_name]

    def __getitem__(self, idx):
        metadata = self.metadata[idx]
        starting_view = imageio.imread(os.path.join(self.folder_path, metadata["starting_view_file"])).astype(np.float32) / 255.0
        target_view = imageio.imread(os.path.join(self.folder_path, metadata["target_view_file"])).astype(np.float32) / 255.0
        render_pose = _to_numpy(metadata["render_pose"])
        target_camera = _to_numpy(metadata["target_camera_matrices"]).astype(np.float32)
        start_camera = _to_numpy(metadata["starting_camera_matrices"]).astype(np.float32)
        scene_name = metadata["scene_name"]
        nearest_pose_ids = _to_numpy(metadata["nearest_pose_ids"]).astype(np.int64).reshape(-1)
        n_src = min(self.num_source_views, len(nearest_pose_ids))
        nearest_pose_ids = np.random.choice(nearest_pose_ids, n_src, replace=False)

        train_rgb_files, train_intrinsics, train_poses = self._train_cameras(scene_name)

        ## First one is the (edited) starting view, the rest are unedited source views
        src_rgbs = [starting_view[..., :3]]
        src_cameras = [start_camera]
        for id in nearest_pose_ids:
            src_rgb = imageio.imread(train_rgb_files[id]).astype(np.float32) / 255.0
            src_rgb = src_rgb[..., [-1]] * src_rgb[..., :3] + 1 - src_rgb[..., [-1]]
            train_pose = train_poses[id]
            train_intrinsics_ = train_intrinsics[id]
            if self.rectify_inplane_rotation:
                train_pose, src_rgb = rectify_inplane_rotation(train_pose, render_pose, src_rgb)

            src_rgbs.append(src_rgb)
            img_size = src_rgb.shape[:2]
            src_camera = np.concatenate(
                (list(img_size), train_intrinsics_.flatten(), train_pose.flatten())
            ).astype(np.float32)
            src_cameras.append(src_camera)

        src_rgbs = np.stack(src_rgbs, axis=0)
        src_cameras = np.stack(src_cameras, axis=0)

        near_depth = 2.0
        far_depth = 6.0
        depth_range = torch.tensor([near_depth, far_depth])

        return {
            "rgb": torch.from_numpy(target_view[..., :3]),
            "camera": torch.from_numpy(target_camera),
            "rgb_path": metadata["target_view_file"],
            "src_rgbs": torch.from_numpy(src_rgbs[..., :3]),  ## first one is the starting view
            "src_cameras": torch.from_numpy(src_cameras),
            "depth_range": depth_range,
        }
