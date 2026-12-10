import math
import time
from collections import deque

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Point, PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Path as NavPath
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from .common import yaw_from_quat


class ExplorationNode(Node):
    """Select frontier goals; let Nav2 plan and control the robot."""

    NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))

    def __init__(self):
        super().__init__('exploration_node')
        defaults = {
            'map_topic': '/map',
            'map_frame': 'map',
            'base_frame': 'base_link',
            'navigation_action': '/navigate_to_pose',
            'min_frontier_cells': 3,
            'free_threshold': 20,
            'robot_radius_m': 0.22,
            'safety_margin_m': 0.08,
            'blacklist_radius_m': 0.50,
            'goal_timeout_sec': 120.0,
            'frontier_gain': 0.15,
            'heading_weight': 1.5,
            'min_goal_distance_m': 0.50,
            'goal_search_radius_m': 0.75,
            'tick_period_sec': 2.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        self.map = None
        self.running = False
        self.active = False
        self.goal_handle = None
        self.sent_at = 0.0
        self.last_goal = None
        self.blacklist = []
        self.last_warning_at = {}
        # RViz diagnostics; Nav2 still computes the actual motion plan.
        viz_qos = QoSProfile(depth=1)
        viz_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        viz_qos.reliability = ReliabilityPolicy.RELIABLE
        self.frontiers_pub = self.create_publisher(MarkerArray, '/osp/frontiers', viz_qos)
        self.preview_path_pub = self.create_publisher(NavPath, '/osp/frontier_path', viz_qos)
        self.frontier_goal_pub = self.create_publisher(PoseStamped, '/osp/frontier_goal', viz_qos)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav_client = ActionClient(
            self, NavigateToPose, self.get_parameter('navigation_action').value
        )
        self.create_subscription(
            OccupancyGrid, self.get_parameter('map_topic').value, self.on_map, 10
        )
        self.create_subscription(Bool, '/osp/start', self.on_start, 10)
        self.create_subscription(Bool, '/osp/finish', self.on_finish, 10)
        period = max(0.1, float(self.get_parameter('tick_period_sec').value))
        self.timer = self.create_timer(period, self.tick)
        self.get_logger().info('Frontier explorer ready; waiting for /osp/start')
        self.get_logger().info('RViz: /osp/frontiers (MarkerArray), /osp/frontier_path (Path), /osp/frontier_goal (Pose)')

    def warn_periodically(self, key, message, interval=5.0):
        """Prevent the same diagnostic from flooding the terminal."""
        now = time.monotonic()
        if now - self.last_warning_at.get(key, float('-inf')) >= interval:
            self.last_warning_at[key] = now
            self.get_logger().warn(message)

    def on_map(self, msg):
        self.map = msg

    def on_start(self, msg):
        if msg.data and not self.running:
            self.running = True
            self.get_logger().info('Exploration started')

    def on_finish(self, msg):
        if msg.data:
            self.running = False
            self.clear_visualization()
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
            self.get_logger().info('Exploration stopped')

    def clear_visualization(self):
        """Remove old exploration overlays so RViz doesn't show a stale goal."""
        marker = Marker()
        marker.action = Marker.DELETEALL
        self.frontiers_pub.publish(MarkerArray(markers=[marker]))
        path = NavPath()
        path.header.frame_id = str(self.get_parameter('map_frame').value)
        path.header.stamp = self.get_clock().now().to_msg()
        self.preview_path_pub.publish(path)

    def publish_visualization(self, frontier_cells, map_msg, path_cells=None, goal=None):
        """Show discovered frontiers and a BFS preview; NOT Nav2's final route.

        goal: optional (world_x, world_y, yaw). path_cells: ordered (cx,cy).
        """
        frame = str(self.get_parameter('map_frame').value)
        stamp = self.get_clock().now().to_msg()
        markers = MarkerArray()
        frontier_marker = Marker()
        frontier_marker.header.frame_id = frame
        frontier_marker.header.stamp = stamp
        frontier_marker.ns = 'frontier_cells'
        frontier_marker.id = 0
        frontier_marker.type = Marker.POINTS
        frontier_marker.action = Marker.ADD
        frontier_marker.pose.orientation.w = 1.0
        frontier_marker.scale.x = max(0.05, map_msg.info.resolution)
        frontier_marker.scale.y = max(0.05, map_msg.info.resolution)
        frontier_marker.color.r = 1.0
        frontier_marker.color.g = 0.65
        frontier_marker.color.b = 0.05
        frontier_marker.color.a = 0.95
        for cx, cy in frontier_cells:
            wx, wy = self.cell_to_world(cx, cy, map_msg)
            frontier_marker.points.append(Point(x=float(wx), y=float(wy), z=0.08))
        markers.markers.append(frontier_marker)

        goal_marker = Marker()
        goal_marker.header.frame_id = frame
        goal_marker.header.stamp = stamp
        goal_marker.ns = 'frontier_goal'
        goal_marker.id = 1
        goal_marker.type = Marker.ARROW
        if goal is None:
            goal_marker.action = Marker.DELETE
        else:
            gx, gy, gyaw = goal
            goal_marker.action = Marker.ADD
            goal_marker.pose.position.x = float(gx)
            goal_marker.pose.position.y = float(gy)
            goal_marker.pose.position.z = 0.12
            goal_marker.pose.orientation.z = math.sin(gyaw / 2.0)
            goal_marker.pose.orientation.w = math.cos(gyaw / 2.0)
            goal_marker.scale.x = 0.38
            goal_marker.scale.y = 0.10
            goal_marker.scale.z = 0.10
            goal_marker.color.g = 1.0
            goal_marker.color.b = 0.20
            goal_marker.color.a = 1.0
            pose = PoseStamped()
            pose.header.frame_id = frame
            pose.header.stamp = stamp
            pose.pose = goal_marker.pose
            self.frontier_goal_pub.publish(pose)
        markers.markers.append(goal_marker)
        self.frontiers_pub.publish(markers)

        preview = NavPath()
        preview.header.frame_id = frame
        preview.header.stamp = stamp
        for cx, cy in (path_cells or []):
            wx, wy = self.cell_to_world(cx, cy, map_msg)
            pose = PoseStamped()
            pose.header = preview.header
            pose.pose.position.x = float(wx)
            pose.pose.position.y = float(wy)
            pose.pose.orientation.w = 1.0
            preview.poses.append(pose)
        self.preview_path_pub.publish(preview)

    def robot_pose(self):
        """Return map-frame robot (x, y, yaw) using TF."""
        tf = self.tf_buffer.lookup_transform(
            str(self.get_parameter('map_frame').value),
            str(self.get_parameter('base_frame').value),
            rclpy.time.Time(),
        )
        translation = tf.transform.translation
        yaw = yaw_from_quat(tf.transform.rotation)
        return float(translation.x), float(translation.y), float(yaw)

    def world_to_cell(self, x, y, msg):
        origin = msg.info.origin
        yaw = yaw_from_quat(origin.orientation)
        dx, dy = x - origin.position.x, y - origin.position.y
        res = msg.info.resolution
        cx = int(math.floor((math.cos(yaw) * dx + math.sin(yaw) * dy) / res))
        cy = int(math.floor((-math.sin(yaw) * dx + math.cos(yaw) * dy) / res))
        return cx, cy

    def cell_to_world(self, cx, cy, msg):
        origin = msg.info.origin
        yaw = yaw_from_quat(origin.orientation)
        dx = (cx + 0.5) * msg.info.resolution
        dy = (cy + 0.5) * msg.info.resolution
        return (
            origin.position.x + math.cos(yaw) * dx - math.sin(yaw) * dy,
            origin.position.y + math.sin(yaw) * dx + math.cos(yaw) * dy,
        )

    @staticmethod
    def angle_difference(target, current):
        """Smallest signed difference between two yaw angles, in radians."""
        return math.atan2(math.sin(target - current), math.cos(target - current))

    def traversable(self, grid, resolution):
        """Inflate known non-free cells, but NOT unexplored (-1) cells.

        Unknown cells remain non-traversable. Keeping them out of obstacle
        inflation allows safe known cells adjacent to unknown to be frontiers.
        Nav2's costmap still performs its own collision checking.
        """
        free_threshold = int(self.get_parameter('free_threshold').value)
        known_free = (grid >= 0) & (grid <= free_threshold)
        known_blocked = grid > free_threshold
        clearance = (
            float(self.get_parameter('robot_radius_m').value)
            + float(self.get_parameter('safety_margin_m').value)
        )
        radius = max(0, int(math.ceil(clearance / resolution)))
        inflated = known_blocked.copy()
        height, width = grid.shape
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy > radius * radius:
                    continue
                dst_y = slice(max(0, dy), min(height, height + dy))
                dst_x = slice(max(0, dx), min(width, width + dx))
                src_y = slice(max(0, -dy), min(height, height - dy))
                src_x = slice(max(0, -dx), min(width, width - dx))
                inflated[dst_y, dst_x] |= known_blocked[src_y, src_x]
        return known_free & ~inflated

    def select_goal(self, robot_x, robot_y, robot_yaw):
        """Choose a reachable, safe cell near a frontier cluster.

        Utility favors shorter paths, heading continuity, and larger frontiers.
        Returns (goal_x, goal_y, goal_yaw) or None.
        """
        msg = self.map
        if msg is None:
            return None
        width, height = int(msg.info.width), int(msg.info.height)
        resolution = float(msg.info.resolution)
        if width <= 0 or height <= 0 or resolution <= 0:
            self.warn_periodically('invalid_map', 'Map metadata is not ready')
            return None
        grid = np.asarray(msg.data, dtype=np.int16).reshape(height, width)
        safe = self.traversable(grid, resolution)
        sx, sy = self.world_to_cell(robot_x, robot_y, msg)
        if not (0 <= sx < width and 0 <= sy < height):
            self.warn_periodically('outside_map', 'Robot pose is outside /map')
            return None

        if not safe[sy, sx]:
            # SLAM may place the initial robot cell in an inflated/unknown cell.
            # Find a nearby safe seed without treating unknown as free.
            seed_radius = max(1, int(math.ceil(0.50 / resolution)))
            candidates = (
                (x, y)
                for y in range(max(0, sy - seed_radius), min(height, sy + seed_radius + 1))
                for x in range(max(0, sx - seed_radius), min(width, sx + seed_radius + 1))
                if safe[y, x] and (x - sx) ** 2 + (y - sy) ** 2 <= seed_radius ** 2
            )
            seed = min(candidates, key=lambda p: (p[0] - sx) ** 2 + (p[1] - sy) ** 2, default=None)
            if seed is None:
                self.warn_periodically('no_seed', 'No safe map cell near the robot')
                return None
            sx, sy = seed

        # 4-connected BFS over known, collision-inflated free space.
        dist = np.full((height, width), -1, dtype=np.int32)
        dist[sy, sx] = 0
        # Parents let us display the same grid route the selector used.
        parent_x = np.full((height, width), -1, dtype=np.int32)
        parent_y = np.full((height, width), -1, dtype=np.int32)
        queue = deque([(sx, sy)])
        frontiers = set()
        while queue:
            x, y = queue.popleft()
            for dx, dy in self.NEIGHBORS:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                if grid[ny, nx] == -1:
                    frontiers.add((x, y))
                elif safe[ny, nx] and dist[ny, nx] < 0:
                    dist[ny, nx] = dist[y, x] + 1
                    parent_x[ny, nx] = x
                    parent_y[ny, nx] = y
                    queue.append((nx, ny))

        if not frontiers:
            self.publish_visualization([], msg)
            self.warn_periodically('no_frontier', 'No reachable exploration frontier')
            return None
        all_frontiers = list(frontiers)

        min_cells = max(1, int(self.get_parameter('min_frontier_cells').value))
        min_distance = max(0.0, float(self.get_parameter('min_goal_distance_m').value))
        search_radius = max(0.0, float(self.get_parameter('goal_search_radius_m').value))
        search_cells = int(math.ceil(search_radius / resolution))
        blacklist_radius = max(0.0, float(self.get_parameter('blacklist_radius_m').value))
        heading_weight = float(self.get_parameter('heading_weight').value)
        frontier_gain = float(self.get_parameter('frontier_gain').value)
        best = None
        kept_clusters = 0

        # Cluster adjacent reachable frontier cells.
        while frontiers:
            seed = frontiers.pop()
            cluster = [seed]
            component_queue = deque([seed])
            while component_queue:
                x, y = component_queue.popleft()
                for dx, dy in self.NEIGHBORS:
                    neighbor = (x + dx, y + dy)
                    if neighbor in frontiers:
                        frontiers.remove(neighbor)
                        cluster.append(neighbor)
                        component_queue.append(neighbor)
            if len(cluster) < min_cells:
                continue
            kept_clusters += 1
            center_x = sum(x for x, _ in cluster) / len(cluster)
            center_y = sum(y for _, y in cluster) / len(cluster)

            # Pick a safe reachable goal near the frontier centroid. This also
            # accommodates a frontier boundary that is unsafe for the robot.
            cx, cy = round(center_x), round(center_y)
            cluster_best = None
            for y in range(max(0, cy - search_cells), min(height, cy + search_cells + 1)):
                for x in range(max(0, cx - search_cells), min(width, cx + search_cells + 1)):
                    if dist[y, x] < 0:
                        continue
                    if (x - center_x) ** 2 + (y - center_y) ** 2 > search_cells ** 2:
                        continue
                    wx, wy = self.cell_to_world(x, y, msg)
                    direct_distance = math.hypot(wx - robot_x, wy - robot_y)
                    if direct_distance < min_distance:
                        continue
                    if any(math.hypot(wx - bx, wy - by) < blacklist_radius for bx, by in self.blacklist):
                        continue
                    travel_distance = float(dist[y, x]) * resolution
                    # Keep candidate close to the selected frontier boundary.
                    candidate_cost = travel_distance + 0.25 * resolution * math.hypot(x - center_x, y - center_y)
                    if cluster_best is None or candidate_cost < cluster_best[0]:
                        cluster_best = (candidate_cost, wx, wy, travel_distance, x, y)

            if cluster_best is None:
                continue
            _, wx, wy, travel_distance, goal_cx, goal_cy = cluster_best
            heading = math.atan2(wy - robot_y, wx - robot_x)
            turn = abs(self.angle_difference(heading, robot_yaw))
            score = (
                travel_distance
                + heading_weight * turn
                - frontier_gain * math.sqrt(len(cluster))
            )
            if best is None or score < best[0]:
                best = (score, wx, wy, heading, goal_cx, goal_cy)

        if best is None:
            self.publish_visualization(all_frontiers, msg)
            self.warn_periodically(
                'no_goal',
                f'Frontier clusters >= {min_cells}: {kept_clusters}; no safe goal passed filters'
            )
            return None
        # Backtrack the selected goal using the BFS parent pointers.
        cell_path = []
        px, py = best[4], best[5]
        while True:
            cell_path.append((px, py))
            if (px, py) == (sx, sy):
                break
            nx, ny = int(parent_x[py, px]), int(parent_y[py, px])
            if nx < 0 or ny < 0:
                self.warn_periodically('preview', 'BFS preview path could not be reconstructed')
                cell_path = []
                break
            px, py = nx, ny
        cell_path.reverse()
        self.publish_visualization(all_frontiers, msg, cell_path, (best[1], best[2], best[3]))
        self.get_logger().info(
            f'Frontier visualization: {len(all_frontiers)} cells, '
            f'{kept_clusters} clusters, BFS preview {len(cell_path)} waypoints'
        )
        return best[1], best[2], best[3]

    def tick(self):
        """Send one Nav2 goal at a time; do not issue movement commands directly."""
        if not self.running:
            return
        if self.map is None:
            self.warn_periodically('waiting_map', 'Waiting for /map')
            return
        if self.active:
            if time.monotonic() - self.sent_at > float(self.get_parameter('goal_timeout_sec').value):
                self.warn_periodically('timeout', 'Navigation goal timed out; exploration paused')
                self.running = False  # Require explicit inspection/restart for safety.
                if self.goal_handle is not None:
                    self.goal_handle.cancel_goal_async()
            return
        try:
            x, y, yaw = self.robot_pose()
        except TransformException as exc:
            self.warn_periodically('tf', f'Waiting for robot TF: {exc}')
            return
        if not self.nav_client.server_is_ready():
            self.warn_periodically('nav2', 'Waiting for Nav2 /navigate_to_pose action server')
            return
        goal_xyyaw = self.select_goal(x, y, yaw)
        if goal_xyyaw is None:
            return
        gx, gy, goal_yaw = goal_xyyaw
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = str(self.get_parameter('map_frame').value)
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = gx
        goal.pose.pose.position.y = gy
        goal.pose.pose.orientation.z = math.sin(goal_yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(goal_yaw / 2.0)
        self.last_goal = (gx, gy)
        self.sent_at = time.monotonic()
        self.active = True
        self.get_logger().info(f'Nav2 frontier goal: ({gx:.2f}, {gy:.2f}), yaw={goal_yaw:.2f}rad')
        try:
            future = self.nav_client.send_goal_async(goal)
            future.add_done_callback(self.on_goal_response)
        except Exception as exc:
            self.active = False
            self.get_logger().error(f'Failed to send Nav2 goal: {exc}')

    def on_goal_response(self, future):
        """Handle Nav2 acceptance/rejection of a requested goal."""
        try:
            handle = future.result()
            if not handle.accepted:
                # The Nav2 action can be discoverable before its lifecycle activation.
                self.warn_periodically('goal_rejected', 'Nav2 rejected the goal; will retry')
                self.active = False
                return
            self.goal_handle = handle
            if not self.running:
                handle.cancel_goal_async()
            handle.get_result_async().add_done_callback(self.on_goal_result)
        except Exception as exc:
            self.get_logger().error(f'Nav2 goal response error: {exc}')
            self.active = False

    def on_goal_result(self, future):
        """Continue after success and blacklist unsuccessful accepted goals."""
        try:
            status = future.result().status
            if status != GoalStatus.STATUS_SUCCEEDED and self.running and self.last_goal is not None:
                self.blacklist.append(self.last_goal)
                self.get_logger().warn(f'Nav2 goal failed (status={status}); blacklisted')
        except Exception as exc:
            self.get_logger().warn(f'Nav2 result error: {exc}')
        self.active = False
        self.goal_handle = None


def main(args=None):
    rclpy.init(args=args)
    node = ExplorationNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
