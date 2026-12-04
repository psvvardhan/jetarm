#!/usr/bin/env python3
import subprocess
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class ColorDetectorViewer(Node):
    def __init__(self):
        super().__init__('jetarm_cam_viewer')
        self.subscription = self.create_subscription(
            Image,
            '/depth_cam/rgb/image_raw',
            self.listener_callback,
            qos_profile_sensor_data
        )
        self.bridge = CvBridge()

        # Voice cooldown settings so it doesn't spam continuously
        self.last_spoken_color = None
        self.last_spoken_time = 0.0
        self.cooldown_seconds = 3.0

        # HSV color ranges (Lower, Upper, Box BGR Color, Speech Text)
        self.color_configs = {
            'RED': {
                'ranges': [
                    (np.array([0, 120, 70]), np.array([10, 255, 255])),
                    (np.array([170, 120, 70]), np.array([180, 255, 255]))
                ],
                'bgr': (0, 0, 255),
                'speech': 'Red color'
            },
            'GREEN': {
                'ranges': [
                    (np.array([35, 100, 70]), np.array([85, 255, 255]))
                ],
                'bgr': (0, 255, 0),
                'speech': 'Green color'
            },
            'BLUE': {
                'ranges': [
                    (np.array([95, 120, 70]), np.array([130, 255, 255]))
                ],
                'bgr': (255, 0, 0),
                'speech': 'Blue color'
            }
        }

        self.get_logger().info("Subscribed with SensorData QoS. Detecting RED, GREEN, and BLUE...")

    def announce_color(self, color_name, speech_text):
        now = time.time()
        # Speak immediately if a NEW color appears, or repeat every 3 seconds for the same color
        if color_name != self.last_spoken_color or (now - self.last_spoken_time) >= self.cooldown_seconds:
            self.last_spoken_color = color_name
            self.last_spoken_time = now
            self.get_logger().info(f"Detected & Speaking: {speech_text}")
            subprocess.Popen(['espeak-ng', speech_text])

    def listener_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        kernel = np.ones((5, 5), np.uint8)

        largest_area = 0
        dominant_color = None

        for color_name, cfg in self.color_configs.items():
            # Combine HSV masks (needed for Red's two ranges)
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in cfg['ranges']:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

            # Clean up small background noise
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 1500:  # Minimum pixel area to ignore tiny background noise
                    x, y, w, h = cv2.boundingRect(cnt)
                    bgr = cfg['bgr']

                    # Draw bounding box and label on screen
                    cv2.rectangle(frame, (x, y), (x + w, y + h), bgr, 3)
                    cv2.rectangle(frame, (x, y - 30), (x + 110, y), bgr, -1)
                    cv2.putText(frame, color_name, (x + 6, y - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

                    # Track the largest/closest cube in view for voice output
                    if area > largest_area:
                        largest_area = area
                        dominant_color = color_name

        if dominant_color is not None:
            self.announce_color(dominant_color, self.color_configs[dominant_color]['speech'])
        else:
            # Reset when no cube is in frame so moving back to the same cube speaks immediately
            self.last_spoken_color = None

        cv2.putText(frame, "Move Joystick to Scan | Press Q to Quit", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow("JetArm Live Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            rclpy.shutdown()


def main():
    rclpy.init()
    node = ColorDetectorViewer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
