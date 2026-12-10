import json
import math
from collections import deque

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener, TransformException

from .common import json_message, stamp_sec, transform_point


class MarkerLocalizerNode(Node):
    def __init__(self):
        super().__init__('marker_localizer_node')
        defaults = {
            'detections_topic': '/osp/aruco_detections',
            'localized_topic': '/osp/localized_markers',
            'scan_topic': '/scan', 'camera_info_topic': '/camera/camera_info',
            'map_frame': 'map', 'max_sync_sec': 0.18,
            'bearing_tolerance_deg': 2.0, 'min_rays': 2,
            'cluster_gap_m': 0.20, 'min_range_m': 0.15,
            'max_range_m': 7.0,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.scans = deque(maxlen=30)
        self.camera_info = None
        self.tf_buffer = Buffer(cache_time=Duration(seconds=15))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.publisher = self.create_publisher(
            String, self.get_parameter('localized_topic').value, 10)
        self.create_subscription(
            String, self.get_parameter('detections_topic').value,
            self.on_detection, 10)
        self.create_subscription(
            LaserScan, self.get_parameter('scan_topic').value,
            self.on_scan, qos_profile_sensor_data)
        self.create_subscription(
            CameraInfo, self.get_parameter('camera_info_topic').value,
            self.on_camera_info, qos_profile_sensor_data)

    def on_camera_info(self, msg):
        self.camera_info = msg

    def on_scan(self, msg):
        self.scans.append(msg)

    def nearest_scan(self, stamp):
        if not self.scans:
            return None
        candidate = min(self.scans,
                        key=lambda s: abs(stamp_sec(s.header.stamp) - stamp))
        if abs(stamp_sec(candidate.header.stamp) - stamp) > float(
                self.get_parameter('max_sync_sec').value):
            return None
        return candidate

    def lookup(self, target, source, stamp):
        return self.tf_buffer.lookup_transform(
            target, source, Time.from_msg(stamp), timeout=Duration(seconds=0.06)
        ).transform

    def on_detection(self, msg):
        try:
            data = json.loads(msg.data)
            info = self.camera_info
            if info is None or info.k[0] == 0 or info.k[4] == 0:
                return
            stamp = data['stamp']
            image_time = float(stamp['sec']) + 1e-9*float(stamp['nanosec'])
            scan = self.nearest_scan(image_time)
            if scan is None:
                return
            cam_frame = data['frame_id'] or info.header.frame_id
            if not cam_frame or not scan.header.frame_id:
                return
            # The ray is defined in the camera optical frame: x right, y down, z forward.
            # CameraInfo must match the image's resolution and optical frame.
            ray_x = (float(data['u'])-float(info.k[2]))/float(info.k[0])
            ray_y = (float(data['v'])-float(info.k[5]))/float(info.k[4])
            ray_norm = math.hypot(ray_x, ray_y, 1.0)
            camera_ray = np.array([ray_x, ray_y, 1.0])/ray_norm
            scan_to_cam = self.lookup(cam_frame, scan.header.frame_id, scan.header.stamp)
            scan_to_map = self.lookup(
                str(self.get_parameter('map_frame').value),
                scan.header.frame_id, scan.header.stamp)
            tolerance = math.radians(float(
                self.get_parameter('bearing_tolerance_deg').value))
            min_range = float(self.get_parameter('min_range_m').value)
            max_range = float(self.get_parameter('max_range_m').value)
            # Search valid LiDAR returns that align with the camera's horizontal bearing.
            candidates = []
            for i, distance in enumerate(scan.ranges):
                if not math.isfinite(distance) or not min_range <= distance <= max_range:
                    continue
                theta = scan.angle_min + i*scan.angle_increment
                p_scan = (distance*math.cos(theta), distance*math.sin(theta), 0.0)
                p_cam = np.array(transform_point(scan_to_cam, p_scan))
                if p_cam[2] <= 0:
                    continue
                bearing_error = abs(math.atan2(p_cam[0], p_cam[2]) -
                                    math.atan2(camera_ray[0], camera_ray[2]))
                if bearing_error <= tolerance:
                    candidates.append((i, distance, p_scan))
            if not candidates:
                return
            # Do not merge points from disconnected surfaces.
            groups = []
            for sample in candidates:
                if (not groups or sample[0] != groups[-1][-1][0] + 1 or
                        abs(sample[1]-groups[-1][-1][1]) > float(
                            self.get_parameter('cluster_gap_m').value)):
                    groups.append([sample])
                else:
                    groups[-1].append(sample)
            groups = [g for g in groups if len(g) >= int(
                self.get_parameter('min_rays').value)]
            if not groups:
                return
            # Closest matching surface: a heuristic, not proof of marker-bearing wall.
            group = min(groups, key=lambda g: float(np.median([x[1] for x in g])))
            point_scan = np.median(np.array([x[2] for x in group]), axis=0)
            point_map = transform_point(scan_to_map, point_scan)
            self.publisher.publish(json_message({
                'id': int(data['id']), 'x': float(point_map[0]),
                'y': float(point_map[1]), 'support': len(group),
                'stamp': stamp
            }))
        except (KeyError, ValueError, TypeError, TransformException) as exc:
            self.get_logger().debug(f'Marker localization skipped: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = MarkerLocalizerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
