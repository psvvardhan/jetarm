#!/usr/bin/env python3
"""
camera_test.py - check the JetArm camera on its own, before it is used in
jetarm_buddy.py / person_follow.py.

It subscribes to the same ROS topic your color_speaker.py uses, and every second
prints the frame rate, picture size and brightness. It saves a snapshot to
camera_test.jpg (open it to see what the camera sees, even without a screen).

Easiest: let this script start (and later stop) the camera driver for you:
    sudo systemctl stop start_app_node.service      # the stock app clashes with the driver
    python3 camera_test.py --launch-camera --show --detect

Or run the two parts yourself, in two terminals:
    terminal 1:  ros2 launch peripherals depth_camera.launch.py
    terminal 2:  python3 camera_test.py --show

Options:
    --show      open a window on the robot's screen (q to quit)
    --detect    also run OpenCV's person detector and draw boxes (tests detection)
    --seconds N stop by itself after N seconds
    --topic T   another image topic (default /depth_cam/rgb/image_raw)

The camera driver output goes to camera_driver.log when --launch-camera is used.
Exit code 0 = pictures were received, 1 = none were.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

DEFAULT_TOPIC = "/depth_cam/rgb/image_raw"
LAUNCH_CMD = ["ros2", "launch", "peripherals", "depth_camera.launch.py"]
STOCK_SERVICE = "start_app_node.service"
HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "camera_test.jpg"
DRIVER_LOG = HERE / "camera_driver.log"


# ------------------------------- camera driver -------------------------------

def service_active():
    try:
        r = subprocess.run(["systemctl", "is-active", STOCK_SERVICE],
                           capture_output=True, text=True, check=False)
        return r.stdout.strip() == "active"
    except FileNotFoundError:
        return False


def start_camera_driver():
    """Start `ros2 launch peripherals depth_camera.launch.py` in its own process group."""
    if service_active():
        print(f"{STOCK_SERVICE} is running and would clash with the camera driver.")
        print(f"Stop it first:   sudo systemctl stop {STOCK_SERVICE}")
        sys.exit(1)
    # A leftover driver container from an earlier run publishes nothing but blocks a clean start.
    subprocess.run(["pkill", "-f", "__ns:=/depth_cam"], check=False)
    time.sleep(1.0)
    print("Starting the camera driver:", " ".join(LAUNCH_CMD))
    print(f"(its output goes to {DRIVER_LOG})")
    log = open(DRIVER_LOG, "ab")
    return subprocess.Popen(LAUNCH_CMD, stdout=log, stderr=subprocess.STDOUT,
                            preexec_fn=os.setsid)


def stop_camera_driver(proc):
    if proc is None or proc.poll() is not None:
        return
    print("Stopping the camera driver...")
    for sig, wait in ((signal.SIGINT, 8), (signal.SIGTERM, 4), (signal.SIGKILL, 2)):
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


# --------------------------------- subscriber ---------------------------------

class Tester:
    def __init__(self, topic):
        self.topic = topic
        self.node = rclpy.create_node("camera_test")
        try:
            from cv_bridge import CvBridge
            self.bridge = CvBridge()
        except Exception as e:
            self.bridge = None
            print(f"(cv_bridge not usable: {e} - using the built-in converter)")
        self.sub = self.node.create_subscription(Image, topic, self.on_image,
                                                 qos_profile_sensor_data)
        self.count = 0
        self.frame = None
        self.fresh = False
        self.encoding = ""
        self.convert_error = None

    def convert(self, msg):
        if self.bridge is not None:
            try:
                return self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except Exception as e:
                print(f"(cv_bridge failed: {e} - using the built-in converter)")
                self.bridge = None
        ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(msg.encoding)
        if ch is None:
            raise ValueError(f"unsupported encoding {msg.encoding!r}")
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        arr = arr[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
        if msg.encoding == "bgr8":
            return arr.copy()
        code = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR,
                "bgra8": cv2.COLOR_BGRA2BGR, "mono8": cv2.COLOR_GRAY2BGR}[msg.encoding]
        return cv2.cvtColor(arr, code)

    def on_image(self, msg):
        try:
            self.frame = self.convert(msg)
        except Exception as e:
            self.convert_error = str(e)
            return
        self.convert_error = None
        self.encoding = msg.encoding
        self.count += 1
        self.fresh = True

    def image_topics_with_publishers(self):
        try:
            return sorted(n for n, types in self.node.get_topic_names_and_types()
                          if "sensor_msgs/msg/Image" in types and self.node.count_publishers(n) > 0)
        except Exception:
            return []


def diagnose(t, launched):
    try:
        pubs = t.node.count_publishers(t.topic)
    except Exception:
        pubs = 0
    print(f"NO PICTURES on {t.topic} yet.")
    if pubs:
        print("  Something publishes this topic, but no pictures arrive: the camera may still be")
        print("  starting, or ROS_DOMAIN_ID differs between the terminals.")
    else:
        print("  Nothing is publishing this topic: the camera driver is not running (or failed).")
        if launched:
            print(f"  Read {DRIVER_LOG} - the last lines show why the driver failed.")
        else:
            print("  Start it:  ros2 launch peripherals depth_camera.launch.py")
            print(f"  (stop {STOCK_SERVICE} first)")
    others = t.image_topics_with_publishers()
    if others:
        print("  Image topics that ARE being published:", ", ".join(others))


# ------------------------------------ main ------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Test the JetArm camera")
    ap.add_argument("--topic", default=DEFAULT_TOPIC)
    ap.add_argument("--launch-camera", action="store_true",
                    help=f"start `{' '.join(LAUNCH_CMD)}` and stop it again at the end")
    ap.add_argument("--show", action="store_true", help="show a window (q quits)")
    ap.add_argument("--detect", action="store_true", help="run a person detector on the pictures")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = Ctrl-C)")
    ap.add_argument("--warn-after", type=float, default=None,
                    help="seconds without pictures before explaining why (default 8, or 25 with "
                         "--launch-camera because the driver takes a while to start)")
    args = ap.parse_args()
    warn_after = args.warn_after if args.warn_after is not None else (25 if args.launch_camera else 8)

    if args.show and "DISPLAY" not in os.environ:
        os.environ["DISPLAY"] = ":0"            # robot's own screen, like color_speaker.py

    proc = start_camera_driver() if args.launch_camera else None

    hog = None
    if args.detect:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    rclpy.init()
    t = Tester(args.topic)
    print(f"Listening on {args.topic} ... (Ctrl-C to stop)")
    start = time.monotonic()
    last_report, last_count, last_snap, last_diag, last_detect = start, 0, 0.0, 0.0, 0.0
    boxes, snap_told = [], False
    try:
        while rclpy.ok():
            rclpy.spin_once(t.node, timeout_sec=0.05)
            now = time.monotonic()
            if args.seconds and now - start >= args.seconds:
                break
            if proc is not None and proc.poll() is not None:
                print(f"The camera driver exited (code {proc.returncode}). See {DRIVER_LOG}")
                break

            if t.fresh:
                t.fresh = False
                frame = t.frame
                if hog is not None and now - last_detect > 0.3:
                    last_detect = now
                    small = cv2.resize(frame, (320, int(frame.shape[0] * 320 / frame.shape[1])))
                    s = frame.shape[1] / 320.0
                    rects, weights = hog.detectMultiScale(small, winStride=(8, 8),
                                                          padding=(8, 8), scale=1.05)
                    boxes = [(int(x * s), int(y * s), int((x + w) * s), int((y + h) * s))
                             for (x, y, w, h), wt in zip(rects, np.ravel(weights)) if wt >= 0.5]
                snap_due = now - last_snap > 5.0 or last_snap == 0.0
                if args.show or snap_due:
                    vis = frame.copy()
                    for x1, y1, x2, y2 in boxes:
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    if snap_due:
                        last_snap = now
                        cv2.imwrite(str(SNAPSHOT), vis)
                        if not snap_told:
                            snap_told = True
                            print(f"snapshot saved (refreshed every 5 s): {SNAPSHOT}")
                    if args.show:
                        cv2.imshow("camera_test (q to quit)", vis)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

            if now - last_report >= 1.0:
                dt, n = now - last_report, t.count - last_count
                last_report, last_count = now, t.count
                if n:
                    h, w = t.frame.shape[:2]
                    bright = float(t.frame.mean())
                    line = f"OK  {n / dt:5.1f} fps  {w}x{h}  encoding={t.encoding}  brightness={bright:.0f}"
                    if hog is not None:
                        line += f"  people={len(boxes)}"
                    if bright < 5:
                        line += "   <- almost black (lens cover? exposure still warming up?)"
                    print(line)
                elif t.convert_error:
                    print("Pictures arrive but cannot be read:", t.convert_error)
                elif now - start >= warn_after and now - last_diag >= 5.0:
                    last_diag = now
                    diagnose(t, proc is not None)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            t.node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()
        if args.show:
            cv2.destroyAllWindows()
        stop_camera_driver(proc)

    print(f"Done. {t.count} pictures received.")
    return 0 if t.count else 1


if __name__ == "__main__":
    sys.exit(main())
