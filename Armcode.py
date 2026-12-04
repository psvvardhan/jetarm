import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64

class GripperControlNode(Node):
    def __init__(self):
        super().__init__('gripper_control_node')
        # Publisher to send position commands to the gripper joint controller
        self.pub = self.create_publisher(Float64, '/gripper_joint_position_controller/command', 10)

    def open_gripper(self):
        # Set a position value to open the gripper (adjust depending on your robot calibration)
        open_pos = Float64()
        open_pos.data = 0.04  # Example open position in meters or radians
        self.pub.publish(open_pos)
        self.get_logger().info('Gripper opened')

    def close_gripper(self):
        # Set a position value to close the gripper
        close_pos = Float64()
        close_pos.data = 0.0  # Example closed position
        self.pub.publish(close_pos)
        self.get_logger().info('Gripper closed')

def main(args=None):
    rclpy.init(args=args)
    node = GripperControlNode()

    try:
        # Open and close gripper with delays for demo
        node.open_gripper()
        rclpy.spin_once(node, timeout_sec=2)  # Wait for 2 seconds
        node.close_gripper()
        rclpy.spin_once(node, timeout_sec=2)  # Wait for 2 seconds
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

