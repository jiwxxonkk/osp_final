import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from std_msgs.msg import Bool, String
from visualization_msgs.msg import Marker, MarkerArray


class ResultManagerNode(Node):
    def __init__(self):
        super().__init__('result_manager_node')
        defaults = {
            'map_topic': '/map', 'localized_topic': '/osp/localized_markers',
            'marker_topic': '/osp/visualization_markers',
            'map_frame': 'map', 'target_count': 3, 'timeout_sec': 600.0,
            'min_observations': 3, 'max_spread_m': 0.50,
            'results_dir': str(Path.home()/'final_ws'/'results')
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.map = None
        self.started_at = None
        self.finished = False
        self.observations = defaultdict(list)
        self.confirmed = {}
        self.marker_pub = self.create_publisher(
            MarkerArray, self.get_parameter('marker_topic').value, 10)
        self.finish_pub = self.create_publisher(Bool, '/osp/finish', 10)
        self.create_subscription(Bool, '/osp/start', self.on_start, 10)
        self.create_subscription(
            OccupancyGrid, self.get_parameter('map_topic').value, self.on_map, 10)
        self.create_subscription(
            String, self.get_parameter('localized_topic').value, self.on_localized, 10)
        self.timer = self.create_timer(0.5, self.tick)

    def on_start(self, msg):
        if msg.data and self.started_at is None and not self.finished:
            self.started_at = time.monotonic()
            self.get_logger().info('Mission timer started')

    def on_map(self, msg):
        self.map = msg

    def on_localized(self, msg):
        if self.finished or self.started_at is None:
            return
        try:
            data = json.loads(msg.data)
            marker_id = int(data['id'])
            x, y = float(data['x']), float(data['y'])
            if not (math.isfinite(x) and math.isfinite(y)):
                return
            observations = self.observations[marker_id]
            if marker_id in self.confirmed:
                old_x, old_y = self.confirmed[marker_id]
                if math.hypot(x-old_x, y-old_y) < float(
                        self.get_parameter('max_spread_m').value):
                    observations.append((x, y))
                    observations[:] = observations[-20:]
                    self.confirmed[marker_id] = tuple(np.median(observations, axis=0))
                return
            observations.append((x, y))
            observations[:] = observations[-20:]
            required = int(self.get_parameter('min_observations').value)
            if len(observations) < required:
                return
            xy = np.asarray(observations, dtype=float)
            center = np.median(xy, axis=0)
            distances = np.linalg.norm(xy-center, axis=1)
            if np.max(distances) <= float(self.get_parameter('max_spread_m').value):
                self.confirmed[marker_id] = (float(center[0]), float(center[1]))
                self.get_logger().info(
                    f'Marker {marker_id} confirmed ({len(self.confirmed)}/'
                    f'{self.get_parameter("target_count").value})')
                if len(self.confirmed) >= int(self.get_parameter('target_count').value):
                    self.stop_and_save('found_all')
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self.get_logger().warn(f'Invalid marker observation: {exc}')

    def publish_markers(self):
        array = MarkerArray()
        now = self.get_clock().now().to_msg()
        frame = str(self.get_parameter('map_frame').value)
        for marker_id, (x, y) in sorted(self.confirmed.items()):
            for offset, marker_type in [(0, Marker.SPHERE), (1, Marker.TEXT_VIEW_FACING)]:
                marker = Marker()
                marker.header.frame_id = frame
                marker.header.stamp = now
                marker.ns = 'osp_targets'
                marker.id = marker_id*2+offset
                marker.type = marker_type
                marker.action = Marker.ADD
                marker.pose.position.x = x
                marker.pose.position.y = y
                marker.pose.position.z = 0.35 if offset else 0.10
                marker.pose.orientation.w = 1.0
                marker.scale.x = 0.2
                marker.scale.y = 0.2
                marker.scale.z = 0.22 if offset else 0.2
                marker.color.a = 1.0
                marker.color.r = 1.0
                marker.color.g = 0.15
                marker.color.b = 0.1
                if offset:
                    marker.text = f'ID {marker_id}'
                array.markers.append(marker)
        self.marker_pub.publish(array)

    def tick(self):
        self.publish_markers()
        if self.started_at is not None and not self.finished:
            if time.monotonic()-self.started_at >= float(
                    self.get_parameter('timeout_sec').value):
                self.stop_and_save('timeout')

    def stop_and_save(self, reason):
        if self.finished:
            return
        self.finished = True
        self.finish_pub.publish(Bool(data=True))
        self.save_results(reason)
        self.get_logger().info(f'Mission finished: {reason}')

    def save_results(self, reason):
        directory = Path(os.path.expanduser(str(
            self.get_parameter('results_dir').value)))
        directory.mkdir(parents=True, exist_ok=True)
        with (directory/'markers.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'x', 'y'])
            for marker_id, (x, y) in sorted(self.confirmed.items()):
                writer.writerow([marker_id, f'{x:.5f}', f'{y:.5f}'])
        with (directory/'mission.json').open('w', encoding='utf-8') as f:
            json.dump({'reason': reason, 'marker_count': len(self.confirmed)}, f,
                      indent=2)
        if self.map is not None:
            self.save_map(directory)

    def save_map(self, directory):
        msg = self.map
        width, height = int(msg.info.width), int(msg.info.height)
        if width <= 0 or height <= 0:
            return
        occupancy = np.asarray(msg.data, dtype=np.int16).reshape(height, width)
        pixels = np.full((height, width), 205, dtype=np.uint8)
        known = occupancy >= 0
        pixels[known] = np.clip(254.0*(1.0-occupancy[known]/100.0), 0, 254).astype(np.uint8)
        # ROS OccupancyGrid has its origin at the bottom-left; PGM rows start at the top.
        pixels = np.flipud(pixels)
        with (directory/'map.pgm').open('wb') as f:
            f.write(f'P5\n{width} {height}\n255\n'.encode('ascii'))
            f.write(pixels.tobytes())
        origin = msg.info.origin
        from .common import yaw_from_quat
        yaw = yaw_from_quat(origin.orientation)
        yaml_text = (f'image: map.pgm\nmode: trinary\n'
                     f'resolution: {msg.info.resolution}\n'
                     f'origin: [{origin.position.x}, {origin.position.y}, {yaw}]\n'
                     f'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
        (directory/'map.yaml').write_text(yaml_text, encoding='utf-8')


def main(args=None):
    rclpy.init(args=args)
    node = ResultManagerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
