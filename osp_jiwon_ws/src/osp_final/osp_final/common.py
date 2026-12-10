import json
import math


def stamp_sec(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def quat_rotate(q, p):
    # Rotate a 3D vector by a ROS geometry_msgs Quaternion.
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n < 1e-12:
        return tuple(p)
    x, y, z, w = x/n, y/n, z/n, w/n
    vx, vy, vz = map(float, p)
    tx = 2.0 * (y*vz - z*vy)
    ty = 2.0 * (z*vx - x*vz)
    tz = 2.0 * (x*vy - y*vx)
    return (vx + w*tx + (y*tz-z*ty),
            vy + w*ty + (z*tx-x*tz),
            vz + w*tz + (x*ty-y*tx))


def transform_point(tf, point):
    rx, ry, rz = quat_rotate(tf.rotation, point)
    return (rx + tf.translation.x, ry + tf.translation.y, rz + tf.translation.z)


def yaw_from_quat(q):
    return math.atan2(2.0*(q.w*q.z + q.x*q.y),
                      1.0 - 2.0*(q.y*q.y + q.z*q.z))


def json_message(data):
    from std_msgs.msg import String
    msg = String()
    msg.data = json.dumps(data, ensure_ascii=False)
    return msg
