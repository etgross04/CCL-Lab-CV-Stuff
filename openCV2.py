from ultralytics import YOLO
import cv2
import numpy as np
import pyzed.sl as sl


def main() -> None:
    svo_path = "RunnersH265.svo"
    output_video = "zed_pose_nose_depth.mp4"

    # COCO-17 keypoint indexing: 0 is Nose
    lines = [(15, 13), (13, 11), (16, 14), (14, 12),
            (11, 12),
            (5, 11), (6, 12), (5, 6),
            (5, 7), (7, 9),
            (6, 8), (8, 10)]

    # Initialize ZED from SVO, enable depth in millimeters (per Stereolabs tutorial)
    # Depth mode defaults to ULTRA; PERFORMANCE/QUALITY also valid
    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.set_from_svo_file(svo_path)
    init_params.svo_real_time_mode = False
    init_params.coordinate_units = sl.UNIT.MILLIMETER

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Error opening SVO: {err}")
        return

    cam_info = zed.get_camera_information()
    width = cam_info.camera_configuration.resolution.width
    height = cam_info.camera_configuration.resolution.height
    fps = max(cam_info.camera_configuration.fps, 25)

    runtime_params = sl.RuntimeParameters()

    left_image = sl.Mat()
    depth_map = sl.Mat()

    # Pose model
    model = YOLO("yolo11n-pose.pt")

    # Video Writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    # Main loop: grab frames, retrieve left image + depth (aligned), run pose, annotate nose depth
    while True:
        grab_err = zed.grab(runtime_params)
        if grab_err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            break
        if grab_err != sl.ERROR_CODE.SUCCESS:
            continue

        zed.retrieve_image(left_image, sl.VIEW.LEFT)          # BGRA 8UC4
        zed.retrieve_measure(depth_map, sl.MEASURE.DEPTH)     # float32 depth in millimeters, aligned to left

        # Convert BGRA, color format for ZED video stored in NumPy array with extra Alpha channel, to BGR, 3 channel for OpenCV/Yolo use
        frame_bgra = left_image.get_data()                    # HxWx4
        frame_bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)

        results = model(frame_bgr, verbose=False)
        if not results:
            writer.write(frame_bgr)
            continue

        res = results[0]
        if res.keypoints is not None and len(res.keypoints) > 0:
            kpts_xy = res.keypoints.xy  # [num_people, num_kpts, 2] on CPU or GPU tensor
            kpts_conf = getattr(res.keypoints, "conf", None)

            for person_idx in range(len(kpts_xy)):
                person_xy = kpts_xy[person_idx].cpu().numpy()
                person_conf = None
                if kpts_conf is not None:
                    person_conf = kpts_conf[person_idx].cpu().numpy()

                for j, (x, y) in enumerate(person_xy):
                    if person_conf is not None and person_conf[j] is not None and person_conf[j] < 0.2:
                        continue
                    if not (x > 0 and y > 0):
                        continue

                    u, v = int(round(x)), int(round(y))

                    if j == 0:
                        #For nose keypoint, 0, draw and annotate depth per Stereolabs API onto video
                        cv2.circle(frame_bgr, (u, v), 6, (255, 0, 255), 3)
                        err_d, depth_mm = depth_map.get_value(u, v)
                        if err_d == sl.ERROR_CODE.SUCCESS and np.isfinite(depth_mm) and depth_mm > 0:
                            z_m = depth_mm / 1000.0
                            cv2.putText(frame_bgr, f"Z={z_m:.2f} m", (u + 10, max(20, v - 10)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    else:
                        cv2.circle(frame_bgr, (u, v), 3, (0, 0, 255), -1)

                # draw lines / bones
                for a, b in lines:
                    xa, ya = person_xy[a]
                    xb, yb = person_xy[b]
                    if person_conf is not None:
                        if person_conf[a] is not None and person_conf[a] < 0.2:
                            continue
                        if person_conf[b] is not None and person_conf[b] < 0.2:
                            continue
                    if xa > 0 and ya > 0 and xb > 0 and yb > 0:
                        cv2.line(frame_bgr, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 0), 2)

        writer.write(frame_bgr)

    writer.release()
    zed.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

#Draw xyz cordinates on their heads, visualize xyz cordinates in matplotlib