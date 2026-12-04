#!/usr/bin/env python3
import os
import subprocess
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class MultiColorAnnouncer(Node):
    def __init__(self):
        super().__init__('multi_color_announcer')
        self.bridge = CvBridge()

        # Standard Hiwonder JetArm RGB topic
        self.topic_name = '/depth_cam/rgb/image_raw'

        self.subscription = self.create_subscription(
            Image,
            self.topic_name,
            self.image_callback,
            qos_profile_sensor_data
        )

        # Track last spoken color and time so it announces immediately when you switch cubes
        self.last_spoken_color = None
        self.last_spoken_time = 0.0
        self.repeat_cooldown = 3.5  # Seconds before repeating the SAME color

        # Pre-create the OpenCV window
        cv2.namedWindow('JetArm RGB Color Detector', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('JetArm RGB Color Detector', 800, 600)
        self.get_logger().info(f'Subscribed to {self.topic_name}. Aim joystick at Red, Green, or Blue cubes!')

    def speak_color(self, color_name):
        now = time.time()
        # Speak immediately if it's a NEW color, or wait for cooldown if it's the SAME color
        if color_name != self.last_spoken_color or (now - self.last_spoken_time >= self.repeat_cooldown):
            self.last_spoken_color = color_name
            self.last_spoken_time = now
            phrase = f'{color_name} color'
            self.get_logger().info(f'SPEAKING: {phrase}')
            # Try espeak-ng first, fallback to espeak if needed
            try:
                subprocess.Popen(['espeak-ng', phrase])
            except FileNotFoundError:
                subprocess.Popen(['espeak', phrase])

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        kernel = np.ones((5, 5), np.uint8)

        # Define HSV ranges and BGR box colors for Red, Green, and Blue
        # Red wraps around 0 and 180 in OpenCV HSV space
        color_configs = [
            {
                'name': 'Red',
                'ranges': [
                    (np.array([0, 115, 70]), np.array([10, 255, 255])),
                    (np.array([170, 115, 70]), np.array([180, 255, 255]))
                ],
                'box_bgr': (0, 0, 255)
            },
            {
                'name': 'Green',
                'ranges': [
                    (np.array([36, 90, 60]), np.array([85, 255, 255]))
                ],
                'box_bgr': (0, 255, 0)
            },
            {
                'name': 'Blue',
                'ranges': [
                    (np.array([95, 110, 60]), np.array([130, 255, 255]))
                ],
                'box_bgr': (255, 0, 0)
            }
        ]

        largest_area = 0
        dominant_color = None

        for cfg in color_configs:
            # Combine masks (needed for Red's two hue ranges)
            mask = None
            for lower, upper in cfg['ranges']:
                part_mask = cv2.inRange(hsv, lower, upper)
                mask = part_mask if mask is None else cv2.bitwise_or(mask, part_mask)

            # Remove small background noise
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 1500:  # Minimum cube size in pixels
                    x, y, w, h = cv2.boundingRect(cnt)
                    bgr = cfg['box_bgr']

                    # Draw bounding box and label
                    cv2.rectangle(frame, (x, y), (x + w, y + h), bgr, 3)
                    cv2.rectangle(frame, (x, y - 30), (x + 110, y), bgr, -1)
                    cv2.putText(frame, cfg['name'].upper(), (x + 8, y - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

                    # Track the largest/closest cube in view for voice announcement
                    if area > largest_area:
                        largest_area = area
                        dominant_color = cfg['name']

        if dominant_color is not None:
            self.speak_color(dominant_color)
        else:
            # Reset last spoken color when no cube is in view so re-scanning speaks right away
            self.last_spoken_color = None

        cv2.putText(frame, 'Scan Cubes with Joystick | Press Q to Quit', (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow('JetArm RGB Color Detector', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            rclpy.shutdown()


def main(args=None):
    if 'DISPLAY' not in os.environ:
        os.environ['DISPLAY'] = ':0'
    rclpy.init(args=args)
    node = MultiColorAnnouncer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
