import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .common import json_message


class ArucoDetectorNode(Node):
    def __init__(self):
        super().__init__('aruco_detector_node')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/osp/aruco_detections')
        self.declare_parameter('min_side_px', 12.0)
        self.bridge = CvBridge()
        aruco = cv2.aruco
        if hasattr(aruco, 'Dictionary_get'):
            dictionary = aruco.Dictionary_get(aruco.DICT_ARUCO_ORIGINAL)
        else:
            dictionary = aruco.getPredefinedDictionary(aruco.DICT_ARUCO_ORIGINAL)
        if hasattr(aruco, 'DetectorParameters_create'):
            parameters = aruco.DetectorParameters_create()
        else:
            parameters = aruco.DetectorParameters()
        self.legacy = not hasattr(aruco, 'ArucoDetector')
        self.dictionary = dictionary
        self.parameters = parameters
        if not self.legacy:
            self.detector = aruco.ArucoDetector(dictionary, parameters)
        self.publisher = self.create_publisher(
            String, self.get_parameter('detections_topic').value, 10)
        self.subscriber = self.create_subscription(
            Image, self.get_parameter('image_topic').value,
            self.on_image, qos_profile_sensor_data)
        self.get_logger().info('ArUco Original detector ready')

    def on_image(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if self.legacy:
                corners, ids, _ = cv2.aruco.detectMarkers(
                    image, self.dictionary, parameters=self.parameters)
            else:
                corners, ids, _ = self.detector.detectMarkers(image)
            if ids is None:
                return
            minimum = float(self.get_parameter('min_side_px').value)
            for marker_id, marker_corners in zip(ids.flatten(), corners):
                xy = np.asarray(marker_corners, dtype=float).reshape(4, 2)
                lengths = np.linalg.norm(xy - np.roll(xy, -1, axis=0), axis=1)
                if float(np.min(lengths)) < minimum:
                    continue
                center = np.mean(xy, axis=0)
                self.publisher.publish(json_message({
                    'id': int(marker_id), 'u': float(center[0]),
                    'v': float(center[1]), 'corners': xy.tolist(),
                    'frame_id': msg.header.frame_id,
                    'stamp': {'sec': int(msg.header.stamp.sec),
                              'nanosec': int(msg.header.stamp.nanosec)}
                }))
        except (cv2.error, ValueError) as exc:
            self.get_logger().warn(f'ArUco image processing failed: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetectorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
