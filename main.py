import argparse
import datetime
import pathlib
import sys
import threading
import time
import cv2
import lietorch
import torch
import tqdm
import yaml
from mast3r_slam.global_opt import FactorGraph

from mast3r_slam.config import load_config, config, set_global_config
from mast3r_slam.dataloader import Intrinsics, load_dataset
import mast3r_slam.evaluate as eval
from mast3r_slam.frame import Mode, SharedKeyframes, SharedStates, create_frame
from mast3r_slam.mast3r_utils import (
    load_mast3r,
    load_retriever,
    mast3r_inference_mono,
)
from mast3r_slam.multiprocess_utils import new_queue, try_get_msg
from mast3r_slam.tracker import FrameTracker
from mast3r_slam.visualization import WindowMsg, run_visualization
from mast3r_slam.save_utils import perform_full_save
from mast3r_slam.transform_utils import pose_json_to_matrix
from mast3r_slam import zmq_utils
import torch.multiprocessing as mp


def relocalization(frame, keyframes, factor_graph, retrieval_database):
    # we are adding and then removing from the keyframe, so we need to be careful.
    # The lock slows viz down but safer this way...
    with keyframes.lock:
        kf_idx = []
        retrieval_inds = retrieval_database.update(
            frame,
            add_after_query=False,
            k=config["retrieval"]["k"],
            min_thresh=config["retrieval"]["min_thresh"],
        )
        kf_idx += retrieval_inds
        successful_loop_closure = False
        if kf_idx:
            keyframes.append(frame)
            n_kf = len(keyframes)
            kf_idx = list(kf_idx)  # convert to list
            frame_idx = [n_kf - 1] * len(kf_idx)
            print("RELOCALIZING against kf ", n_kf - 1, " and ", kf_idx)
            if factor_graph.add_factors(
                frame_idx,
                kf_idx,
                config["reloc"]["min_match_frac"],
                is_reloc=config["reloc"]["strict"],
            ):
                retrieval_database.update(
                    frame,
                    add_after_query=True,
                    k=config["retrieval"]["k"],
                    min_thresh=config["retrieval"]["min_thresh"],
                )
                print("Success! Relocalized")
                successful_loop_closure = True
                keyframes.T_WC[n_kf - 1] = keyframes.T_WC[kf_idx[0]].clone()
            else:
                keyframes.pop_last()
                print("Failed to relocalize")

        if successful_loop_closure:
            if config["use_calib"]:
                factor_graph.solve_GN_calib()
            else:
                factor_graph.solve_GN_rays()
        return successful_loop_closure


def run_backend(cfg, model, states, keyframes, K):
    set_global_config(cfg)

    device = keyframes.device
    factor_graph = FactorGraph(model, keyframes, K, device)
    retrieval_database = load_retriever(model)

    mode = states.get_mode()
    while mode is not Mode.TERMINATED:
        mode = states.get_mode()
        if mode == Mode.INIT or states.is_paused():
            time.sleep(0.01)
            continue
        if mode == Mode.RELOC:
            frame = states.get_frame()
            success = relocalization(frame, keyframes, factor_graph, retrieval_database)
            if success:
                states.set_mode(Mode.TRACKING)
            states.dequeue_reloc()
            continue
        idx = -1
        with states.lock:
            if len(states.global_optimizer_tasks) > 0:
                idx = states.global_optimizer_tasks[0]
        if idx == -1:
            time.sleep(0.01)
            continue

        # Graph Construction
        kf_idx = []
        # k to previous consecutive keyframes
        n_consec = 1
        for j in range(min(n_consec, idx)):
            kf_idx.append(idx - 1 - j)
        frame = keyframes[idx]
        retrieval_inds = retrieval_database.update(
            frame,
            add_after_query=True,
            k=config["retrieval"]["k"],
            min_thresh=config["retrieval"]["min_thresh"],
        )
        kf_idx += retrieval_inds

        lc_inds = set(retrieval_inds)
        lc_inds.discard(idx - 1)
        if len(lc_inds) > 0:
            print("Database retrieval", idx, ": ", lc_inds)

        kf_idx = set(kf_idx)  # Remove duplicates by using set
        kf_idx.discard(idx)  # Remove current kf idx if included
        kf_idx = list(kf_idx)  # convert to list
        frame_idx = [idx] * len(kf_idx)
        if kf_idx:
            factor_graph.add_factors(
                kf_idx, frame_idx, config["local_opt"]["min_match_frac"]
            )

        with states.lock:
            states.edges_ii[:] = factor_graph.ii.cpu().tolist()
            states.edges_jj[:] = factor_graph.jj.cpu().tolist()

        if config["use_calib"]:
            factor_graph.solve_GN_calib()
        else:
            factor_graph.solve_GN_rays()

        with states.lock:
            if len(states.global_optimizer_tasks) > 0:
                idx = states.global_optimizer_tasks.pop(0)




if __name__ == "__main__":
    mp.set_start_method("spawn")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"
    save_frames = False
    datetime_now = str(datetime.datetime.now()).replace(" ", "_")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="quest")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--save-as", default="default")
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--calib", default="")
    parser.add_argument("--publish", default=False, help="Publish pointcloud and query pose over ZMQ")
    parser.add_argument(
        "--state-server-address",
        default="tcp://0.0.0.0:6002",
        help=(
            "Bind a ZMQ REP server that returns serialized keyframes and current pose "
            "when queried (e.g., tcp://0.0.0.0:6002). Leave empty to disable."
        ),
    )

    args = parser.parse_args()
    if args.dataset == "quest":
        args.publish = True
        args.calib = "config/intrinsics.yaml"
        args.config = "config/calib.yaml"
    if args.publish == False:
        args.state_server_address = ""
    print(args.calib)
    load_config(args.config)
    print(args.dataset)
    print(config)

    if args.publish:
        zmq_utils.init_pointcloud_zmq_publisher()  # default tcp://127.0.0.1:5555
        zmq_utils.init_pose_client()  # default tcp://127.0.0.1:6001
    print("ZMQ initialized.")
    manager = mp.Manager()
    main2viz = new_queue(manager, args.no_viz)
    viz2main = new_queue(manager, args.no_viz)
    print("loading dataset")
    dataset = load_dataset(args.dataset)
    dataset.subsample(config["dataset"]["subsample"])
    h, w = dataset.get_img_shape()[0]
    print(f"Dataset has {len(dataset)} frames of size {w}x{h}.")

    if args.calib:
        with open(args.calib, "r") as f:
            intrinsics = yaml.load(f, Loader=yaml.SafeLoader)
        config["use_calib"] = True
        dataset.use_calibration = True
        dataset.camera_intrinsics = Intrinsics.from_calib(
            dataset.img_size,
            intrinsics["width"],
            intrinsics["height"],
            intrinsics["calibration"],
        )

    # remove the trajectory from the previous run
    pose_save_lock = threading.Lock()
    pose_counter_state = {"value": 0}
    save_dir = None
    if dataset.save_results:
        save_dir, seq_name = eval.prepare_savedir(args, dataset)

    def save_snapshot(threshold):
        if not dataset.save_results:
            raise RuntimeError("Dataset is not configured to save results.")
        with pose_save_lock:
            save_path = perform_full_save(
                save_dir,
                pose_counter_state["value"],
                dataset,
                keyframes,
                threshold,
                args,
                T_RM_value=zmq_utils.get_T_RM(),
            )
            pose_counter_state["value"] += 1
        return save_path

    keyframes = SharedKeyframes(manager, h, w)
    states = SharedStates(manager, h, w)
    shutdown_event = threading.Event()
    start_event = threading.Event()
    start_wait_printed = False
    states.pause()

    def request_shutdown():
        if shutdown_event.is_set():
            return
        print("[state_server] Shutdown requested.")
        shutdown_event.set()
        states.set_mode(Mode.TERMINATED)

    def handle_start_signal():
        if start_event.is_set():
            return False
        print("[state_server] Received start command; beginning frame processing.")
        start_event.set()
        states.unpause()
        return True

    if args.state_server_address:
        save_cb = save_snapshot if dataset.save_results else None
        zmq_utils.start_keyframe_pose_server(
            args.state_server_address,
            keyframes,
            states,
            save_cb,
            request_shutdown,
            handle_start_signal,
        )
        print(
            "[state_server] Awaiting 'start' command on controller socket before grabbing first frame."
        )
    else:
        start_event.set()

    if not args.no_viz:
        viz = mp.Process(
            target=run_visualization,
            args=(config, states, keyframes, main2viz, viz2main),
        )
        viz.start()

    model = load_mast3r(device=device)
    model.share_memory()
    print("Model loaded.")
    has_calib = dataset.has_calib()
    use_calib = config["use_calib"]

    if use_calib and not has_calib:
        print("[Warning] No calibration provided for this dataset!")
        sys.exit(0)
    K = None
    if use_calib:
        K = torch.from_numpy(dataset.camera_intrinsics.K_frame).to(
            device, dtype=torch.float32
        )
        print("Using dataset calibration")
        print(dataset.camera_intrinsics.K_frame)
        keyframes.set_intrinsics(K)

    tracker = FrameTracker(model, keyframes, device)
    last_msg = WindowMsg()
    print("Starting backend...")
    backend = mp.Process(target=run_backend, args=(config, model, states, keyframes, K))
    backend.start()
    print("Backend started.")
    i = 0
    fps_timer = time.time()

    frames = []

    while True:
        if shutdown_event.is_set():
            print("[main] Shutdown flag set, terminating main loop.")
            break

        mode = states.get_mode()
        if mode == Mode.TERMINATED:
            print("[main] Mode TERMINATED received, exiting main loop.")
            break
        msg = try_get_msg(viz2main)
        last_msg = msg if msg is not None else last_msg

        if last_msg.is_terminated:
            states.set_mode(Mode.TERMINATED)
            break

        if not start_event.is_set():
            if not start_wait_printed:
                print(
                    "[main] Waiting for 'start' command on controller socket before processing frames."
                )
                start_wait_printed = True
            states.pause()
            time.sleep(0.05)
            continue

        if last_msg.safe_pointcloud:
            print("saving pointcloud")
            try:
                saved_path = save_snapshot(last_msg.C_conf_threshold)
                print(f"[save] Snapshot stored at {saved_path}")
            except Exception as exc:
                print(f"[save] Failed to save snapshot: {exc}")

            if args.publish:
                zmq_utils.send_reconstruction_over_zmq_with_color(
                    keyframes, last_msg.C_conf_threshold
                )

        if last_msg.is_paused and not last_msg.next:
            states.pause()
            time.sleep(0.01)
            continue

        if not last_msg.is_paused:
            states.unpause()

        if i == len(dataset):
            states.set_mode(Mode.TERMINATED)
            break

        keyframe_timestamp = time.time()
        timestamp, img = dataset[i]
        if save_frames:
            frames.append(img)

        # get frame's last camera pose
        T_WC = (
            lietorch.Sim3.Identity(1, device=device)
            if i == 0
            else states.get_frame().T_WC
        )
        frame = create_frame(i, img, T_WC, img_size=dataset.img_size, device=device)

        if mode == Mode.INIT:
            print("[anchor] Initializing map frame...")
            # Initialize via mono inference, and encoded features needed for database
            X_init, C_init = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X_init, C_init)
            keyframes.append(frame)
            states.queue_global_optimization(len(keyframes) - 1)
            states.set_mode(Mode.TRACKING)
            states.set_frame(frame)

            # --- Anchor MASt3R map frame to real-world / Quest using first timestamp ---
            if i == 0 and (args.publish == True or args.publish == "true" or args.publish == "True"):
                if zmq_utils.get_T_RM() is None:
                    print("[anchor] T_RM is None, querying initial Quest pose...")

                    pose_resp = zmq_utils.query_quest_pose(keyframe_timestamp)
                    print("[anchor] pose_resp:", pose_resp)
                    print("[anchor] Queried initial Quest pose at ts", keyframe_timestamp)
                    if pose_resp is not None:
                        T_R_C0 = pose_json_to_matrix(pose_resp)
                        # If your pose is actually camera<-real, use np.linalg.inv here.
                        # T_RM = np.linalg.inv(T_R_C0)
                        zmq_utils.set_T_RM(T_R_C0)
                        print("[anchor] Set T_RM (map->real) from initial Quest pose.")
                    else:
                        print(
                            "[anchor] WARNING: could not get initial Quest pose; "
                            "map remains in MASt3R frame."
                        )
            if args.publish:
                zmq_utils.send_reconstruction_over_zmq_with_color(
                    keyframes, last_msg.C_conf_threshold
                )
            i += 1
            continue

        if mode == Mode.TRACKING:
            add_new_kf, match_info, try_reloc = tracker.track(frame)
            if try_reloc:
                states.set_mode(Mode.RELOC)
            states.set_frame(frame)

        elif mode == Mode.RELOC:
            X, C = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X, C)
            states.set_frame(frame)
            states.queue_reloc()
            # In single threaded mode, make sure relocalization happen for every frame
            while config["single_thread"]:
                with states.lock:
                    if states.reloc_sem.value == 0:
                        break
                time.sleep(0.01)

        else:
            raise Exception("Invalid mode")

        if add_new_kf:
            keyframes.append(frame)
            states.queue_global_optimization(len(keyframes) - 1)

            if args.publish:
                zmq_utils.send_reconstruction_over_zmq_with_color(
                    keyframes, last_msg.C_conf_threshold
                )

            # In single threaded mode, wait for the backend to finish
            while config["single_thread"]:
                with states.lock:
                    if len(states.global_optimizer_tasks) == 0:
                        break
                time.sleep(0.01)

        # log time
        if i % 30 == 0:
            FPS = i / (time.time() - fps_timer)
            print(f"FPS: {FPS}")
        i += 1

    if dataset.save_results:
        try:
            save_snapshot(last_msg.C_conf_threshold)
        except Exception as exc:
            print(f"[save] Failed to save final snapshot: {exc}")

    if save_frames:
        savedir = pathlib.Path(f"logs/frames/{datetime_now}")
        savedir.mkdir(exist_ok=True, parents=True)
        for i, frame_img in tqdm.tqdm(
            enumerate(frames), total=len(frames)
        ):
            frame_img = (frame_img * 255).clip(0, 255)
            frame_img = cv2.cvtColor(frame_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(f"{savedir}/{i}.png", frame_img)

    print("done")
    backend.join()
    if not args.no_viz:
        viz.join()
