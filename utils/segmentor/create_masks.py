import os
# if using Apple MPS, fall back to CPU for unsupported ops
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

sam2_root_dir = "../../sam2"
Visualize = False  # whether to visualize each frame with clicks and masks

# select the device for computation
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"using device: {device}")

if device.type == "cuda":
    # use bfloat16 for the entire notebook
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
elif device.type == "mps":
    print(
        "\nSupport for MPS devices is preliminary. SAM 2 is trained with CUDA and might "
        "give numerically different outputs and sometimes degraded performance on MPS. "
        "See e.g. https://github.com/pytorch/pytorch/issues/84936 for a discussion."
    )

from sam2.build_sam import build_sam2_video_predictor

sam2_checkpoint = f"{sam2_root_dir}/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)

def show_mask(mask, ax, obj_id=None, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        cmap = plt.get_cmap("tab10")
        cmap_idx = 0 if obj_id is None else obj_id
        color = np.array([*cmap(cmap_idx)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_points(coords, labels, ax, marker_size=200):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0, 0, 0, 0), lw=2))

# `video_dir` a directory of JPEG frames with filenames like `<frame_index>.jpg`
repo_root = Path(__file__).resolve().parents[2]
dataset_path = (repo_root / "dataset_path.txt").read_text().strip()
video_dir = Path(dataset_path).resolve() / "rgb"
video_dir = str(video_dir)



# scan all the JPEG frame names in this directory
frame_names = [
    p for p in os.listdir(video_dir)
    if os.path.splitext(p)[-1] in [".png",".jpg", ".jpeg", ".JPG", ".JPEG"]
]
frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

inference_state = predictor.init_state(video_path=video_dir)
predictor.reset_state(inference_state)


import json
import os
from collections import defaultdict

import numpy as np


def load_sam2_clicks_from_pointcloud_json(json_path, frame_names):
    """
    Convert the pointcloud-label JSON (from ply2points.py) into per-frame
    SAM2 click annotations, grouped by (frame_idx, obj_id).

    Each point in json has:
      - "index": object id (string or int)
      - "label": 0/1
      - "projections": [{"frame": "000000", "u": ..., "v": ...}, ...]

    Returns:
        A list of dicts, each:
        {
          "frame_idx": int,
          "obj_id": int,
          "points": np.ndarray (N, 2),  # [[u, v], ...]
          "labels": np.ndarray (N,),    # 1=pos, 0=neg
        }
    """

    # Map frame base name ("000001") -> index in frame_names list
    name_to_idx = {
        os.path.splitext(os.path.basename(fn))[0]: i
        for i, fn in enumerate(frame_names)
    }

    with open(json_path, "r") as f:
        data = json.load(f)

    # key: (frame_idx, obj_id)
    per_frame_obj = defaultdict(lambda: {"points": [], "labels": []})

    for pt in data["points"]:
        # SAM2 object id = point's index field
        obj_id_raw = pt.get("index", 0)
        try:
            obj_id = int(obj_id_raw)
        except (TypeError, ValueError):
            # if it's some string, you could map it to an int; for now default 0
            obj_id = 0

        lbl = int(pt["label"])

        for proj in pt["projections"]:
            frame_key = proj["frame"]          # e.g. "000001"
            if frame_key not in name_to_idx:
                continue

            frame_idx = name_to_idx[frame_key]
            u = float(proj["u"])
            v = float(proj["v"])

            key = (frame_idx, obj_id)
            per_frame_obj[key]["points"].append([u, v])
            per_frame_obj[key]["labels"].append(lbl)

    # Convert accumulators to numpy arrays
    result = []
    for (frame_idx, obj_id), info in sorted(per_frame_obj.items(), key=lambda x: (x[0][0], x[0][1])):
        points = np.asarray(info["points"], dtype=np.float32)  # (N, 2)
        labels = np.asarray(info["labels"], dtype=np.int32)    # (N,)
        result.append(
            {
                "frame_idx": frame_idx,
                "obj_id": obj_id,
                "points": points,
                "labels": labels,
            }
        )

    return result


click_annotations = load_sam2_clicks_from_pointcloud_json(
    json_path="./run/points.json",
    frame_names=frame_names,
)

for ann in click_annotations:
    frame_idx = ann["frame_idx"]
    obj_id    = ann["obj_id"]
    points    = ann["points"]
    labels    = ann["labels"]

    _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=frame_idx,
        obj_id=obj_id,   # <-- use the index field as SAM2 object id
        points=points,
        labels=labels,
    )

    if Visualize:
        img = Image.open(os.path.join(video_dir, frame_names[frame_idx]))
        plt.figure(figsize=(9, 6))
        plt.title(f"frame {frame_idx}, obj_id {obj_id}")
        plt.imshow(img)
        show_points(points, labels, plt.gca())
        show_mask((out_mask_logits[0] > 0.0).cpu().numpy(),
                  plt.gca(), obj_id=out_obj_ids[0])
        plt.show()


# run propagation throughout the video and collect the results in a dict
video_segments = {}  # video_segments contains the per-frame segmentation results
for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
    video_segments[out_frame_idx] = {
        out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
        for i, out_obj_id in enumerate(out_obj_ids)
    }
for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
    inference_state,
    reverse=True,
):
    video_segments.setdefault(out_frame_idx, {})
    for i, out_obj_id in enumerate(out_obj_ids):
        video_segments[out_frame_idx][out_obj_id] = (
            out_mask_logits[i] > 0.0
        ).cpu().numpy()


output_mask_dir = "./run/mask_outputs"
base_npy_dir = os.path.join(output_mask_dir, "npy")
base_png_dir = os.path.join(output_mask_dir, "png")
os.makedirs(base_npy_dir, exist_ok=True)
os.makedirs(base_png_dir, exist_ok=True)
vis_frame_stride = 1
plt.close("all")

for out_frame_idx in sorted(video_segments.keys()):
    img_path = os.path.join(video_dir, frame_names[out_frame_idx])
    img = Image.open(img_path)
    W, H = img.size  # PIL: (width, height)

    if Visualize:
        plt.figure(figsize=(6, 4))
        plt.title(f"frame {out_frame_idx}")
        plt.imshow(img)

    for out_obj_id, out_mask in video_segments[out_frame_idx].items():
        binary_mask = out_mask.astype(np.uint8)
        binary_mask = np.squeeze(binary_mask)

        if binary_mask.ndim == 1:
            if binary_mask.size != H * W:
                raise ValueError(
                    f"Cannot reshape mask of size {binary_mask.size} to ({H}, {W})"
                )
            binary_mask = binary_mask.reshape(H, W)

        if binary_mask.ndim == 3:
            if binary_mask.shape[0] == 1:
                binary_mask = binary_mask[0]
            elif binary_mask.shape[-1] == 1:
                binary_mask = binary_mask[..., 0]
            else:
                raise ValueError(f"Unexpected 3D mask shape: {binary_mask.shape}")

        if binary_mask.ndim != 2:
            raise ValueError(f"Mask must be 2D after processing, got {binary_mask.shape}")

        # --- NEW: per-object subfolders ---
        obj_npy_dir = os.path.join(base_npy_dir, str(out_obj_id))
        obj_png_dir = os.path.join(base_png_dir, str(out_obj_id))
        os.makedirs(obj_npy_dir, exist_ok=True)
        os.makedirs(obj_png_dir, exist_ok=True)

        npy_path = os.path.join(obj_npy_dir, f"{out_frame_idx:06d}.npy")
        png_path = os.path.join(obj_png_dir, f"{out_frame_idx:06d}.png")

        np.save(npy_path, binary_mask)
        Image.fromarray((binary_mask * 255).astype(np.uint8), mode="L").save(png_path)

        if Visualize:
            show_mask(binary_mask, plt.gca(), obj_id=out_obj_id)

    if Visualize:
        plt.show()
