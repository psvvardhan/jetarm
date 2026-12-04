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


class RedCubeAnnouncer(Node):
    def __init__(self):
        super().__init__('red_cube_announcer')
        self.bridge = CvBridge()

        # Automatically find the active RGB image topic
        self.topic_name = self.find_rgb_topic()
        self.get_logger().info(f'Connecting to camera topic: {self.topic_name}')

        # Use qos_profile_sensor_data so frames are never dropped due to QoS mismatch
        self.subscription = self.create_subscription(
            Image,
            self.topic_name,
            self.image_callback,
            qos_profile_sensor_data
        )

        self.first_frame = False
        self.last_spoken_time = 0.0
        self.cooldown_seconds = 3.0

        # Pre-create the OpenCV window so it appears on screen immediately
        cv2.namedWindow('JetArm Red Cube Detector', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('JetArm Red Cube Detector', 800, 600)

    def find_rgb_topic(self):
        # Wait briefly for graph discovery
        time.sleep(1.0)
        topics = [name for name, _ in self.get_topic_names_and_types()]
        preferred = [
            '/depth_cam/rgb/image_raw',
            '/camera/color/image_raw',
            '/ascamera/rgb0/image',
            '/usb_cam/image_raw',
        ]
        for p in preferred:
            if p in topics:
                return p
        for t in topics:
            if 'image' in t and 'depth' not in t and 'compressed' not in t:
                return t
        return '/depth_cam/rgb/image_raw'

    def speak(self, text):
        now = time.time()
        if now - self.last_spoken_time >= self.cooldown_seconds:
            self.last_spoken_time = now
            self.get_logger().info(f'SPEAKING: {text}')
            subprocess.Popen(['espeak-ng', text])

    def image_callback(self, msg):
        if not self.first_frame:
            self.first_frame = True
            self.get_logger().info('LIVE VIDEO RECEIVED! Showing window on screen.')

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # Convert BGR to HSV for reliable red detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Red color range in OpenCV HSV (wraps around 0 and 180)
        lower_red1 = np.array([0, 110, 60])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 110, 60])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)

        # Remove small noise spots
        kernel = np.ones((5, 5), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        red_found = False
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1200:  # Minimum cube size threshold
                red_found = True
                x, y, w, h = cv2.boundingRect(cnt)
                # Draw bounding box around the red cube
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                # Label the bounding box as RED
                cv2.rectangle(frame, (x, y - 30), (x + 85, y), (0, 255, 0), -1)
                cv2.putText(frame, 'RED', (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        if red_found:
            self.speak('Red color')

        cv2.putText(frame, 'Move Joystick | Press Q to Quit', (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('JetArm Red Cube Detector', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            rclpy.shutdown()


def main(args=None):
    if 'DISPLAY' not in os.environ:
        os.environ['DISPLAY'] = ':0'
    rclpy.init(args=args)
    node = RedCubeAnnouncer()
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
