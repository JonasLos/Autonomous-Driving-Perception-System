#!/usr/bin/env python3
"""Replay recorded measurements through the real object_aggregator, offline, and score cone tracks.

    source /opt/ros/jazzy/setup.bash; source ~/.local/opt/adps_custom_msgs/setup.bash
    python3 scripts/cone_tracks_ab.py BAG [BAG ...] [--param sparse_classes=none] [--dump out.pkl]

The bags need /perception/measurements/{camera_lidar,lidar,radar}, /tf_static and odometry (planner
bags from 2026-12-08 on). Nothing is published on the live graph: own domain, localhost, and the
node's methods are called directly with the bag's receive time as the clock.

Standing objects are put in the world with the odometry pose; per 2 m world cell the script reports
the first range at which a CONFIRMED (or coasting, as the planner bridge accepts) track was there.
--untracked P SEED re-creates what the detector publishes once boxes ByteTrack dropped are kept: in
camera frames with yaw rate >= 2 deg/s, every --cone X,Y (world) inside the image is measured with
probability P, 0.15 m noise and no tracker id. It is a SIMULATION of that input, not a recording.
"""
import argparse
import collections
import math
import os
import random
import sys

os.environ.update(RMW_IMPLEMENTATION="rmw_fastrtps_cpp", ROS_DOMAIN_ID="88",
                  ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src", p) for p in ("object_fusion", "perception_common", "radar_ros")]

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions  # noqa: E402
from rosidl_runtime_py.utilities import get_message  # noqa: E402
from fusion_msgs.msg import Detection3D  # noqa: E402
import object_fusion.object_aggregator_node as agg  # noqa: E402

agg.get_package_share_directory = lambda p: os.path.join(ROOT, "src", p)
# TODO(blue): OFFSET, YAW and the /novatel/oem7/odom_grid topic are the WHITE jeep's. On the blue jeep
# (EGO_YAW_IN_LIDAR_DEG +0.60, replays carry /novatel/oem7/odom) the cone scoring is wrong until they are
# read from perception_common.configs / the bag; the aggregator replay itself is unaffected.
OFFSET = (0.67, -0.097)
YAW = math.radians(5.35)
M = "/perception/measurements/"


def read(bag):
    r = SequentialReader()
    r.open(StorageOptions(uri=bag, storage_id="mcap"), ConverterOptions("", ""))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    want = {M + "camera_lidar", M + "lidar", M + "radar", "/tf_static", "/novatel/oem7/odom_grid"}
    rows = []
    while r.has_next():
        topic, data, ts = r.read_next()
        if topic in want:
            rows.append((ts * 1e-9, topic, deserialize_message(data, get_message(types[topic]))))
    return rows


def replay(rows, params, cones=(), p_untracked=0.0, seed=0):
    """[(t, [(id, class, status, world x, world y, range, |v|, velocity_valid)])], as published."""
    overrides = [Parameter(k, value=v) for k, v in params.items()]
    cls = agg.ObjectAggregatorNode
    old = cls.__mro__[1].__init__
    node_init = lambda self, name, **kw: old(self, name, parameter_overrides=overrides, **kw)  # noqa: E731
    agg.Node.__init__ = node_init
    try:
        node = cls()
    finally:
        agg.Node.__init__ = old
    clock, out, rng = [0.0], [], random.Random(seed)
    node._now = lambda: clock[0]
    od = [(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m) for _, k, m in rows if k.endswith("odom_grid")]
    T = np.array([o[0] for o in od])
    q = [o[1].pose.pose.orientation for o in od]
    yaw = np.unwrap([math.atan2(2 * (a.w * a.z + a.x * a.y), 1 - 2 * (a.y * a.y + a.z * a.z)) for a in q])
    X = np.array([o[1].pose.pose.position.x for o in od])
    Y = np.array([o[1].pose.pose.position.y for o in od])
    pose = lambda t: (np.interp(t, T, X), np.interp(t, T, Y), np.interp(t, T, yaw))  # noqa: E731

    class Pub:
        def publish(self, msg):
            if not hasattr(msg, "objects"):
                return
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            x, y, a = pose(t)
            c, s = math.cos(a), math.sin(a)
            got = []
            for o in msg.objects:
                ex, ey = o.pose.position.x + OFFSET[0], o.pose.position.y + OFFSET[1]
                got.append((o.track_id, o.class_name, o.track_status, x + c * ex - s * ey, y + s * ex + c * ey,
                            math.hypot(ex, ey) * (1 if ex > 0 else -1), math.hypot(o.velocity.x, o.velocity.y),
                            o.velocity_valid))
            out.append((t, got))
    node._pub = node._markers = Pub()
    for now, topic, msg in rows:
        clock[0] = now
        if topic == "/tf_static":
            for tf in msg.transforms:
                node._tf_buffer.set_transform_static(tf, "bag")
        elif topic.endswith("odom_grid"):
            node._odom_cb(msg)
            node._pump()
        elif topic.endswith("camera_lidar"):
            if p_untracked > 0.0:
                t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                x, y, a = pose(t)
                rate = math.degrees((np.interp(t + .05, T, yaw) - np.interp(t - .05, T, yaw)) / .1)
                dets = list(msg.detections)
                for cx, cy in (cones if abs(rate) >= 2.0 else ()):
                    dx, dy = cx - x, cy - y
                    ex = dx * math.cos(a) + dy * math.sin(a) - OFFSET[0]
                    ey = -dx * math.sin(a) + dy * math.cos(a) - OFFSET[1]
                    lx, ly = ex * math.cos(YAW) + ey * math.sin(YAW), -ex * math.sin(YAW) + ey * math.cos(YAW)
                    if not 8.0 < ex < 60.0 or not bool(agg.in_image([np.array([lx, ly])])[0]):
                        continue
                    if rng.random() > p_untracked:
                        continue
                    d = Detection3D()
                    d.class_name, d.score = "cone", 0.6
                    d.pose.position.x, d.pose.position.y = lx + rng.gauss(0, .15), ly + rng.gauss(0, .15)
                    d.size.x = d.size.y = 0.3
                    d.size.z = 0.5
                    dets.append(d)
                msg = type(msg)(header=msg.header, detections=dets)
            node._cam_cb(msg)
        elif topic.endswith("/lidar"):
            node._lidar_cb(msg)
        else:
            node._radar_cb(msg)
    node.destroy_node()
    return out


def first_confirmed(out, cones, radius=1.5):
    """Per cone: range at first confirmed track, % of frames with one from there to 8 m ahead, ids, p95 error."""
    res = []
    for cx, cy in cones:
        first, n, hit, ids, err = None, 0, 0, set(), []
        for _, objs in out:
            near = [o for o in objs if o[2] in (1, 2) and o[5] > 0 and math.hypot(o[3] - cx, o[4] - cy) < radius]
            if near and first is None:
                first = near[0][5]
            if first is not None:
                n += 1
                hit += bool(near)
            ids |= {o[0] for o in near}
            err += [math.hypot(o[3] - cx, o[4] - cy) for o in near]
        res.append((first, len(ids), float(np.percentile(err, 95)) if err else float("nan")))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bags", nargs="+")
    ap.add_argument("--param", action="append", default=[], help="aggregator parameter, name=value")
    ap.add_argument("--cone", action="append", default=[], help="world X,Y of a known cone")
    ap.add_argument("--untracked", nargs=2, type=float, default=(0.0, 0), metavar=("P", "SEED"))
    ap.add_argument("--dump")
    a = ap.parse_args()
    conv = lambda v: {"true": True, "false": False}.get(v, float(v) if v.replace(".", "").replace("-", "").isdigit() else v)  # noqa: E731,E501
    # As scripts/run_marked.sh runs it.
    params = dict(radar_rate_lag_s=0.15, cluster_velocity_enable=True)
    params.update({k: conv(v) for k, v in (p.split("=", 1) for p in a.param)})
    cones = [tuple(float(v) for v in c.split(",")) for c in a.cone]
    rclpy.init()
    dump = {}
    for bag in a.bags:
        out = replay(read(bag), params, cones, a.untracked[0], int(a.untracked[1]))
        conf = collections.defaultdict(set)
        for _, objs in out:
            for o in objs:
                if o[2]:
                    conf[o[1]].add(o[0])
        print(os.path.basename(bag.rstrip("/")), "confirmed tracks:", {k: len(v) for k, v in sorted(conf.items())},
              "| cones (first confirmed m, ids, p95 err m):",
              [(None if f is None else round(f, 1), n, round(e, 2)) for f, n, e in first_confirmed(out, cones)])
        dump[bag] = out
    if a.dump:
        import pickle
        pickle.dump(dump, open(a.dump, "wb"))
    rclpy.shutdown()


if __name__ == "__main__":
    main()
