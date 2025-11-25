from ultralytics import YOLO
import cv2
import numpy as np
import pyzed.sl as sl
import os
import csv
from math import hypot
import torch

try:
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False

#
def main() -> None:
    svo_path = "RunnersH265.svo"
    output_dir = "nose_depth_outputs"
    os.makedirs(output_dir, exist_ok=True)

    # COCO-17 keypoint indexing: 0 is Nose
    lines = [(15, 13), (13, 11), (16, 14), (14, 12),
            (11, 12),
            (5, 11), (6, 12), (5, 6),
            (5, 7), (7, 9),
            (6, 8), (8, 10)]

    # Pose model
    model = YOLO("yolo11n-pose.pt")
    model.to(torch.device("cuda"))

    # Depth modes to evaluate
    depth_mode_names = []
    depth_modes = []
    for name in ["PERFORMANCE", "QUALITY", "ULTRA", "NEURAL", "NEURAL_PLUS"]:
        if hasattr(sl.DEPTH_MODE, name):
            depth_mode_names.append(name)
            depth_modes.append(getattr(sl.DEPTH_MODE, name))

    for mode_name, mode_enum in zip(depth_mode_names, depth_modes):
        print(f"Processing depth mode: {mode_name}")

        # Initialize ZED for this depth mode
        zed = sl.Camera()
        init_params = sl.InitParameters()
        init_params.set_from_svo_file(svo_path)
        init_params.svo_real_time_mode = False
        init_params.coordinate_units = sl.UNIT.MILLIMETER
        init_params.depth_mode = mode_enum

        err = zed.open(init_params)
        if err != sl.ERROR_CODE.SUCCESS:
            print(f"Error opening SVO in mode {mode_name}: {err}")
            continue

        cam_info = zed.get_camera_information()
        width = cam_info.camera_configuration.resolution.width
        height = cam_info.camera_configuration.resolution.height
        fps = max(cam_info.camera_configuration.fps, 25)

        runtime_params = sl.RuntimeParameters()

        left_image = sl.Mat()
        depth_map = sl.Mat()

        # Simple nearest-neighbor tracker on nose keypoint
        next_track_id = 1
        tracks = {}  # track_id -> {"last": (u,v), "times": [], "depths": []}
        dist_threshold = 80.0
        frame_idx = 0

        # Also record long CSV rows: (time_s, track_id, depth_m)
        records = []

        while True:
            grab_err = zed.grab(runtime_params)
            if grab_err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
                break
            if grab_err != sl.ERROR_CODE.SUCCESS:
                continue

            zed.retrieve_image(left_image, sl.VIEW.LEFT)
            zed.retrieve_measure(depth_map, sl.MEASURE.DEPTH)

            frame_bgra = left_image.get_data()
            frame_bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)

            time_s = frame_idx / float(fps)
            frame_idx += 1

            results = model(frame_bgr, verbose=False)
            if not results:
                continue

            res = results[0]
            noses = []
            if res.keypoints is not None and len(res.keypoints) > 0:
                kpts_xy = res.keypoints.xy
                kpts_conf = getattr(res.keypoints, "conf", None)

                for person_idx in range(len(kpts_xy)):
                    person_xy = kpts_xy[person_idx].cpu().numpy()
                    person_conf = None
                    if kpts_conf is not None:
                        person_conf = kpts_conf[person_idx].cpu().numpy()

                    # keypoint 0 is nose
                    x, y = person_xy[0]
                    conf_ok = True
                    if person_conf is not None and person_conf[0] is not None and person_conf[0] < 0.2:
                        conf_ok = False
                    if conf_ok and x > 0 and y > 0:
                        noses.append((int(round(x)), int(round(y))))

            # Assign noses to existing tracks (nearest neighbor)
            assigned_track_ids = set()
            for u, v in noses:
                best_id = None
                best_d = 1e9
                for tid, t in tracks.items():
                    d = hypot(u - t["last"][0], v - t["last"][1])
                    if d < best_d and d <= dist_threshold:
                        best_d = d
                        best_id = tid
                if best_id is None:
                    best_id = next_track_id
                    next_track_id += 1
                    tracks[best_id] = {"last": (u, v), "times": [], "depths": []}
                else:
                    tracks[best_id]["last"] = (u, v)

                err_d, depth_mm = depth_map.get_value(u, v)
                if err_d == sl.ERROR_CODE.SUCCESS and np.isfinite(depth_mm) and depth_mm > 0:
                    z_m = float(depth_mm) / 1000.0
                    tracks[best_id]["times"].append(time_s)
                    tracks[best_id]["depths"].append(z_m)
                    records.append((time_s, best_id, z_m))
                assigned_track_ids.add(best_id)

        # Close camera for this mode
        zed.close()

        # Write CSV (long format: time_s, person_id, depth_m)
        csv_path = os.path.join(output_dir, f"nose_depth_{mode_name}.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "person_id", "depth_m"])
            for t, pid, z in records:
                w.writerow([f"{t:.4f}", pid, f"{z:.4f}"])

        # Plot per person
        if HAVE_MPL:
            plt.figure(figsize=(16, 9))
            max_gap_s = 0.5  # break line if no measurements for > 0.5 seconds
            for pid, tdata in sorted(tracks.items()):
                if len(tdata["times"]) == 0:
                    continue
                ts = tdata["times"]
                zs = tdata["depths"]
                if len(ts) != len(zs):
                    continue
                # Split into contiguous segments so lines don't jump across long gaps
                seg_t = [ts[0]]
                seg_z = [zs[0]]
                for i in range(1, len(ts)):
                    if ts[i] - ts[i - 1] > max_gap_s:
                        if len(seg_t) > 1:
                            plt.plot(seg_t, seg_z, linewidth=2.0)
                        seg_t = [ts[i]]
                        seg_z = [zs[i]]
                    else:
                        seg_t.append(ts[i])
                        seg_z.append(zs[i])
                if len(seg_t) > 1:
                    plt.plot(seg_t, seg_z, linewidth=2.0)
            plt.xlabel("Time (s)", fontsize=14)
            plt.ylabel("Distance (m)", fontsize=14)
            plt.title(f"Nose distance vs time — {mode_name}", fontsize=16)
            #plt.legend(loc="best", fontsize="medium")
            plt.grid(True, alpha=0.4)
            plot_path = os.path.join(output_dir, f"nose_depth_{mode_name}.png")
            plt.tight_layout()
            plt.savefig(plot_path, dpi=300)
            plt.close()
        else:
            print("matplotlib not available; skipping plot generation.")


if __name__ == "__main__":
    main()

#For every individual, find the first time they appear in the frame, subtract from their initial depth to get relative depth over time