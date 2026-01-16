from pathlib import Path
import shutil

import mast3r_slam.evaluate as eval


def save_dataset_path(path_input: str):
    """
    Saves the given path (prefixed by the current working directory)
    to a file called 'dataset_path.txt' located in the same directory
    as this Python script. Overwrites the file if it already exists.
    """
    script_dir = Path(__file__).resolve().parent.parent
    abs_path = (Path.cwd() / path_input).resolve()
    out_path = script_dir / "dataset_path.txt"

    with open(out_path, "w") as f:
        f.write(str(abs_path))

    print(f"[save] Saved dataset path to {out_path}")
    print(f"[save] Dataset path: {abs_path}")


def perform_full_save(
    save_root,
    pose_counter,
    dataset,
    keyframes,
    c_conf_threshold,
    args,
    T_RM_value=None,
):
    if save_root is None:
        raise RuntimeError("Save directory is not initialized.")

    save_dir = save_root / str(pose_counter)
    eval.save_traj(
        save_dir,
        "poses.txt",
        dataset.timestamps,
        keyframes,
        T_RM=T_RM_value,
    )
    eval.save_reconstruction(
        save_dir,
        "pointcloud.ply",
        keyframes,
        c_conf_threshold,
        T_RM=T_RM_value,
        save_npz=True,
    )
    eval.save_keyframes(
        save_dir / "rgb",
        dataset.timestamps,
        keyframes,
    )
    if args.calib != "":
        if args.dataset == "quest":
            shutil.copy2("./config/intrinsics.json", save_dir / "intrinsics.json")
    save_dataset_path(save_dir)
    return save_dir.resolve()
