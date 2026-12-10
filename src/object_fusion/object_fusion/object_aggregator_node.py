"""The track-level aggregator: three measurement streams + ego motion -> /perception/objects.

``publish_mode`` defaults to ``filtered``: the published position is the EKF state, fused from
camera+LiDAR and radar, with velocity and covariance. It started as ``passthrough`` -- the
camera+LiDAR measurements republished with the filter running only INTERNALLY -- which is how the
radar node was introduced too, and it was switched on 2026-09-17 by the user once the filter beat
its input with radar held out (median range error 1.57 -> 1.21 m, jumps > 2 m 4.4% -> 2.9%,
lag +0.04 m) and they had watched it in RViz. ``publish_mode:=passthrough`` is the rollback;
the set of published objects is identical in both modes, only their position differs.

TIME. Measurements are released in CAPTURE order across sensors by a fixed-lag queue, and the
filter predicts to each measurement's own stamp before updating it. This is deliberately NOT
StampMatchedBuffer -- that is a pairwise matcher, one slow reference against one fast stream,
which is the right tool for fusion_node and wrong for three streams. The cost is stated rather
than hidden: output lags real time by ``measurement_lag``. Do not "fix" that by predicting to
wall-clock now before publishing; it would break the invariant that an output describes the
moment it is stamped with, and hide the latency from every consumer.

EGO YAW. The INS twist is body-referenced and the state lives in lidar_tc; those frames differ
by the measured -5.35 deg. Note that this error is NOT observable from inside the filter --
prediction and state carry the same wrong velocity, so the innovation goes to zero and the
track's velocity silently absorbs it. Verify it with scripts/object_ab.py --ego-yaw, which
measures it filter-free, never from this node's own residuals.
"""

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
import yaml
from ament_index_python.packages import get_package_share_directory

import tf2_ros
from geometry_msgs.msg import Vector3
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from fusion_msgs.msg import Detection3DArray, FusedObject, FusedObjectArray

from perception_common.stamp_sync import apply_bounded_parameters

from object_fusion import frames
from object_fusion.projection import in_image
from object_fusion.association import apply_sticky_ids, associate_radar, solve_assignment
from object_fusion.lidar_clusters import associate_clusters
from object_fusion.ego_motion import EgoTwist, TwistBuffer
from object_fusion.measurement_queue import DEFAULT_LAG_S, Measurement, MeasurementQueue
from object_fusion.tracker import (
    CAMERA_GATE_CHI2, RADAR_GATE_CHI2, gated_update, compensated_range_rate, init_from_radar, kalman_update,
    lidar_measurement, predict, process_noise, radar_R, radar_h_and_H, range_is_trustworthy,
    RADAR_SIGMA_RANGE_RATE, TURN_VELOCITY_K, radar_rate_lag, turn_velocity_sigma,
    velocity_is_significant, wrap_deg,
)
from object_fusion.cluster_velocity import (
    CAMERA_STALE_S, DEFAULT_CLASSES, DEFAULT_SIGMA, DEFAULT_WINDOW_S, ClusterHistory, OdomFrame,
    median_slope_velocity, parse_classes, velocity_measurement, velocity_observed,
)
from object_fusion.detection_geometry import ExtentFilter
from object_fusion.track_store import (
    SENSOR_CAMERA, SENSOR_LIDAR, SENSOR_RADAR, SPARSE_COAST_S, SPARSE_MISS_LOGODDS, Track, TrackStore,
    camera_expected, radar_expected,
)

NAN = float("nan")


class _Sweep:
    __slots__ = ("range", "azimuth", "range_rate", "amplitude", "track_id")

    def __init__(self, dets):
        self.range = np.array([d.radar_range for d in dets], dtype=np.float64)
        self.azimuth = np.array([d.radar_azimuth_deg for d in dets], dtype=np.float64)
        self.range_rate = np.array([d.radar_range_rate for d in dets], dtype=np.float64)
        self.amplitude = np.array([d.radar_amplitude for d in dets], dtype=np.float64)
        self.track_id = np.array([d.radar_track_id for d in dets], dtype=np.int32)


#: A backwards jump larger than this is a REWIND -- a looping replay or a new bag -- not the
#: ordinary out-of-order arrival the clock rule below absorbs (the camera path is slower than the
#: radar's, so measurements genuinely interleave by tens of milliseconds).
REWIND_S = 1.0

#: A camera measurement older than this is not a reference for the radar range gate: at 10 Hz it
#: means the camera has missed the object for two frames, and an object can move.
CAMERA_REF_MAX_AGE_S = 0.3

#: Baseline of the ego-acceleration difference for the radar lag model. The INS twist is 100 Hz and
#: smooth; 0.2 s keeps the noise well under the 0.1 m/s^2 that matters (0.1 s lag -> 0.01 m/s).
ACCEL_DIFF_S = 0.2

#: Position sigma of a cluster centroid, both axes. A cluster is the whole object's footprint,
#: not a face, so it is isotropic -- unlike the camera+LiDAR measurement, which is far better
#: across the ray than along it. INVENTED; the cluster A/B's ~1 m association gate is the evidence
#: that this is the right order of magnitude, nothing finer.
CLUSTER_SIGMA_M = 0.5


class ObjectAggregatorNode(Node):
    def __init__(self):
        super().__init__("object_aggregator")
        cfg = yaml.safe_load(
            open(get_package_share_directory("object_fusion") + "/config/topics.yaml",
                 encoding="utf-8"))
        m = cfg["topics"]["measurements"]
        self._out_topic = cfg["topics"]["object_fusion"]["objects"]
        self._marker_topic = cfg["topics"]["object_fusion"]["markers"]
        self._ego_frame = cfg["topics"]["frames"]["ego"]

        # ---- gates, all default OFF ----
        # passthrough: publish the RAW camera+LiDAR measurement position, so the filter runs
        # and logs but genuinely cannot reach the output. An earlier version published the
        # filtered state in both modes and only blanked the covariance, which meant the safety
        # gate did not gate anything.
        # filtered is the default since 2026-09-17 (the user's call, after watching it live).
        self._publish_mode = str(self.declare_parameter("publish_mode", "filtered").value)
        self._enable_radar_only_birth = bool(
            self.declare_parameter("enable_radar_only_birth", False).value)
        self._ego_yaw_deg = float(self.declare_parameter(
            "ego_yaw_correction_deg", frames.EGO_YAW_IN_LIDAR_DEG).value)
        # Charge a camera MISS only where the track projects inside the image. camera_expected()
        # alone tests transform.py's crop (x 0-150 m, |y| <= 20 m), which is far wider than the
        # image: the image ends at about -17..-20 deg on the right and +11.5 deg on the left. A
        # track just outside it was charged -0.8 per camera frame (-8/s) that it could never
        # answer, against at most +4/s from clusters at 10 Hz. It died ~1 s after leaving the
        # image -- the pedestrian dropped while passing, 2026-10-08, with clusters still on it.
        # ON by default since 2026-10-08, after the user watched it hold the pedestrian live.
        # Rollback: ros2 param set /object_aggregator camera_miss_in_image_only false
        self._camera_miss_in_image_only = bool(
            self.declare_parameter("camera_miss_in_image_only", True).value)

        self._lag = float(self.declare_parameter("measurement_lag", DEFAULT_LAG_S).value)
        self._sigma_long = float(self.declare_parameter("sigma_long", 2.0).value)
        self._sigma_lat = float(self.declare_parameter("sigma_lat", 1.0).value)
        self._output_timeout = float(self.declare_parameter("output_timeout", 0.5).value)
        # Widest Euclidean gap at which a camera detection may claim an existing track. It is
        # the one association bound here that is not in a sensor's native space, and it exists
        # only to stop a birth-per-frame in a crowded scene. MEASURED 2026-09-16 (it started
        # invented): 6 m against 4 m over a full replay loop, below.
        #
        # Narrowing it to 4 m was measured and REJECTED. It does recover objects -- orphaned
        # measurements 10.5% -> 9.0% over a full replay loop -- but it pays for them with
        # births beside tracks that are still coasting: two published boxes on ONE measurement
        # went 3.0% -> 5.6%. The merge distance bound below buys the same objects far more
        # cheaply. ASSOC_MAX_DIST=4.0 reaches the measured alternative without a rebuild.
        self._assoc_max_dist = float(self.declare_parameter("assoc_max_dist", 6.0).value)
        # How far apart two tracks may be and still be called one object. The Mahalanobis
        # clause in should_merge cannot answer that on its own -- it measures distance in units
        # of a covariance that grows without limit while a track coasts -- so the reach is
        # bounded in metres here. Set it to inf to get the original unbounded behaviour back.
        self._merge_max_dist = float(self.declare_parameter("merge_max_dist", 2.5).value)
        # Refuse a radar return that sits further from the track's RECENT camera range than the
        # camera's own spread allows (3 sigma_along, inside RANGE_TRUST_MAX_M only). At 40-80 m
        # radar was pulling vehicle tracks 3+ m too far: the LiDAR on that bearing shows the
        # vehicle at the camera range and nothing at the radar range in 83% of those updates
        # (multipath ghosts). On: 119 -> 27 such updates, at -0.6% radar updates overall. See
        # tracker.camera_radar_range_cap. false restores the old behaviour.
        self._radar_camera_gate = bool(self.declare_parameter("radar_camera_gate", True).value)
        # 360-degree LiDAR clusters, which may only SUSTAIN a track the camera started. They are
        # what keeps an object alive once the car has passed it: measured, the rear sector is the
        # best covered of all (65-70% at 15-60 m against ~1% chance), and holding through the
        # side-sector blind zone takes departing tracks from 25% to 45% held, median 0.7 -> 4.3 s.
        # See lidar_cluster_detector_node. ON by default since 2026-09-23, by the user's
        # decision: paired block-by-block against a clusters-off arm on the same drive it removes
        # 1.3-1.7 points of orphaned measurements (two independent pairs, both resolved), and it
        # is the only thing that keeps an object alive once the car has passed it. Rollback:
        # ENABLE_LIDAR_CLUSTERS=false, or run_fusion.sh --no-clusters.
        self._enable_lidar_clusters = bool(
            self.declare_parameter("enable_lidar_clusters", True).value)
        # Velocity honesty (2026-09-22). While the vehicle yaws, an object's bearing sweeps and
        # the LiDAR returns inside its 2D box change, so the measured position moves across the
        # ray and the filter reads motion that is not there. k is the coefficient of the extra
        # velocity sigma that produces, |omega| * range; 1.0 was measured (k=2 keeps only 58% of
        # real motion, k=0.5 leaves 22.5% of the false arrows).
        # ROLLBACK: turn_velocity_k:=0.0 restores the pre-2026-09-22 behaviour exactly -- no
        # covariance inflation AND no significance test, so velocity_valid is true whenever the
        # filter is running with odometry. Anything > 0 is the honest rule at that strength.
        self._turn_velocity_k = float(
            self.declare_parameter("turn_velocity_k", TURN_VELOCITY_K).value)
        # Stopping the false velocity on standing obstacles being passed (2026-11-09), both OFF until
        # the four-arm replay is reported. radar_rate_lag_s models the ESR range-rate's lag behind
        # the geometry, for every track (tracker.radar_rate_lag); 0 is off. cluster_velocity_enable
        # applies a windowed velocity fit from a track's own LiDAR clusters once the camera has lost
        # it, for cluster_velocity_classes only (cluster_velocity.py has why that is people).
        self._radar_rate_lag_s = float(self.declare_parameter("radar_rate_lag_s", 0.0).value)
        # 2026-11-13: the same lag shows under ego acceleration (braking in front of a standing
        # dummy read -0.9 m/s). Only acts when radar_rate_lag_s > 0; false restores the 11-09 model.
        self._radar_rate_lag_accel = bool(self.declare_parameter("radar_rate_lag_accel", True).value)
        self._cluster_velocity_enable = bool(
            self.declare_parameter("cluster_velocity_enable", False).value)
        self._cluster_velocity_window = float(
            self.declare_parameter("cluster_velocity_window", DEFAULT_WINDOW_S).value)
        self._cluster_velocity_sigma = float(
            self.declare_parameter("cluster_velocity_sigma", DEFAULT_SIGMA).value)
        self._cluster_velocity_classes = parse_classes(
            self.declare_parameter("cluster_velocity_classes", DEFAULT_CLASSES).value)
        # Outer bound on a sticky ByteTrack claim. Generous on purpose: the claim is meant to
        # survive the 14 m road-adoption jump that breaks a position-only associator, and only
        # to refuse a RECYCLED id that would teleport a track.
        self._sticky_sanity_dist = float(
            self.declare_parameter("sticky_sanity_dist", 20.0).value)
        # /odom_grid and /odom are BIT-IDENTICAL in every twist component and differ only in
        # pose yaw, by a constant 1.287 deg of UTM grid convergence. This node uses the twist
        # ONLY, so the two are interchangeable here.
        #
        # The default is /odom rather than /odom_grid for one practical reason: topics.yaml's
        # replay_input category lists `ins: /novatel/oem7/odom`, so that is what
        # play_rosbag.sh actually replays. Defaulting to /odom_grid meant the node subscribed
        # to a topic no replay ever published, and starved silently. Set odom_topic to
        # /novatel/oem7/odom_grid on the vehicle if that is what is running there.
        odom_topic = str(self.declare_parameter(
            "odom_topic", "/novatel/oem7/odom").value)
        self._odom_topic = odom_topic
        pump = float(self.declare_parameter("pump_period", 0.02,
                                            ParameterDescriptor(read_only=True)).value)

        self._twist = TwistBuffer(duration=8.0)
        self._odom_frame = OdomFrame()
        self._cluster_velocity_updates = 0
        self._queue = MeasurementQueue(lag=self._lag)
        # Classes YOLO sees but the LiDAR often misses (cones): a camera miss costs less and the
        # camera-only coast is longer (track_store.SPARSE_MISS_LOGODDS), and a detection claims such a
        # track only within sparse_assoc_max_dist -- cones stand ~6 m apart, so at assoc_max_dist the
        # next cone's detection took over a coasting track and carried it along. "none" = off.
        text = str(self.declare_parameter("sparse_classes", "cone").value)
        self._sparse_classes = frozenset() if text.strip() == "none" else parse_classes(text)
        self._sparse_miss = float(
            self.declare_parameter("sparse_miss_logodds", SPARSE_MISS_LOGODDS).value)
        self._sparse_coast = float(self.declare_parameter("sparse_coast_s", SPARSE_COAST_S).value)
        self._sparse_assoc = float(self.declare_parameter("sparse_assoc_max_dist", 3.0).value)
        self._store = self._new_store()
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self._tf_cache = {}
        self._last_t = None
        self._last_publish = None
        self._cam_rejected = 0
        self._cam_applied = 0
        self._cluster_updates = 0
        self._cam_forced = 0
        self._skipped_no_odom = 0
        self._dt_stats, self._dt_nonpos = {}, {}
        self._rewinds = 0
        self._last_odom_warn = None

        self._pub = self.create_publisher(FusedObjectArray, self._out_topic, 10)
        self._markers = self.create_publisher(MarkerArray, self._marker_topic, 10)
        self.create_subscription(Detection3DArray, m["camera_lidar"], self._cam_cb, 10)
        self.create_subscription(Detection3DArray, m["radar"], self._radar_cb, 10)
        if self._enable_lidar_clusters:
            self.create_subscription(Detection3DArray, m["lidar"], self._lidar_cb, 10)
        self.create_subscription(Odometry, odom_topic, self._odom_cb, 50)
        if pump > 0.0:
            self.create_timer(pump, self._pump)
        self.create_timer(5.0, self._log_stats)
        self.create_timer(0.5, self._watchdog)
        self.add_on_set_parameters_callback(self._on_set_parameters)

        self.get_logger().info(
            f"object_aggregator -> {self._out_topic} (frame {self._ego_frame}) | "
            f"publish_mode={self._publish_mode} "
            f"enable_radar_only_birth={self._enable_radar_only_birth} "
            f"ego_yaw={self._ego_yaw_deg:+.2f}deg lag={self._lag:.3f}s odom={odom_topic}")
        if self._publish_mode == "passthrough":
            self.get_logger().warning(
                "publish_mode=passthrough (ROLLBACK): the filter runs but the OUTPUT is a "
                "passthrough of the camera+LiDAR measurements -- no radar range, no velocity. "
                "The default is publish_mode:=filtered.")


    # ------------------------------------------------------------------ housekeeping
    def _new_store(self):
        return TrackStore(enable_radar_only_birth=self._enable_radar_only_birth,
                          sparse_classes=self._sparse_classes,
                          sparse_miss_logodds=self._sparse_miss,
                          sparse_coast_s=self._sparse_coast)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def _stamp(header):
        return header.stamp.sec + header.stamp.nanosec * 1e-9

    def _on_set_parameters(self, params):
        for p in params:
            if p.name == "publish_mode" and str(p.value) not in ("passthrough", "filtered"):
                return SetParametersResult(successful=False,
                                           reason="publish_mode must be passthrough|filtered")
        ok, reason, applied = apply_bounded_parameters(params, {
            "measurement_lag": (self._queue, "lag"),
            "output_timeout": (self, "_output_timeout"),
            "sigma_long": (self, "_sigma_long"),
            "sigma_lat": (self, "_sigma_lat"),
            "turn_velocity_k": (self, "_turn_velocity_k"),
            "radar_rate_lag_s": (self, "_radar_rate_lag_s"),
            "cluster_velocity_window": (self, "_cluster_velocity_window"),
            "cluster_velocity_sigma": (self, "_cluster_velocity_sigma"),
        })
        if not ok:
            return SetParametersResult(successful=False, reason=reason)
        for p in params:
            if p.name == "publish_mode":
                self._publish_mode = str(p.value)
                self.get_logger().warning(f"publish_mode -> {self._publish_mode}")
            elif p.name == "enable_radar_only_birth":
                self._enable_radar_only_birth = bool(p.value)
                self._store.enable_radar_only_birth = self._enable_radar_only_birth
                self.get_logger().warning(
                    f"enable_radar_only_birth -> {self._enable_radar_only_birth}")
            elif p.name == "ego_yaw_correction_deg":
                self._ego_yaw_deg = float(p.value)
            elif p.name == "camera_miss_in_image_only":
                self._camera_miss_in_image_only = bool(p.value)
                self.get_logger().warning(
                    f"camera_miss_in_image_only -> {self._camera_miss_in_image_only}")
            elif p.name == "radar_rate_lag_accel":
                self._radar_rate_lag_accel = bool(p.value)
                self.get_logger().warning(f"radar_rate_lag_accel -> {self._radar_rate_lag_accel}")
            elif p.name == "cluster_velocity_enable":
                self._cluster_velocity_enable = bool(p.value)
                self.get_logger().warning(
                    f"cluster_velocity_enable -> {self._cluster_velocity_enable}")
            elif p.name == "cluster_velocity_classes":
                self._cluster_velocity_classes = parse_classes(p.value)
        return SetParametersResult(successful=True)

    def _accrue(self, tr, sensor, hit, expected, t):
        """Accrue existence for one track from one sensor's outcome.

        ``expected`` is the whole point: a miss counts against a track ONLY where the sensor
        could actually have seen it. Charging a track for being outside the radar's field of
        view, or past transform.py's crop, kills real objects for being invisible -- which is
        how existence logic usually fails silently.
        """
        dt = 0.0 if tr.last_existence_t is None else max(0.0, t - tr.last_existence_t)
        self._store.update_existence(tr, sensor, hit, expected, dt)
        tr.last_existence_t = t

    def _lookup(self, target, source):
        key = (source, target)
        if key in self._tf_cache:
            return self._tf_cache[key]
        try:
            tf = self._tf_buffer.lookup_transform(target, source, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return None
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        c, s = math.cos(yaw), math.sin(yaw)
        out = (np.array([[c, -s], [s, c]]),
               np.array([tf.transform.translation.x, tf.transform.translation.y]))
        self._tf_cache[key] = out
        return out

    # -------------------------------------------------------------------- callbacks
    def _odom_cb(self, msg: Odometry):
        tw = msg.twist.twist
        self._twist.add(EgoTwist(self._stamp(msg.header), tw.linear.x, tw.linear.y,
                                 tw.angular.z))

    def _cam_cb(self, msg: Detection3DArray):
        self._queue.add(Measurement(self._stamp(msg.header), "camera_lidar", msg))
        self._pump()

    def _radar_cb(self, msg: Detection3DArray):
        self._queue.add(Measurement(self._stamp(msg.header), "radar", msg))
        self._pump()

    def _lidar_cb(self, msg: Detection3DArray):
        self._queue.add(Measurement(self._stamp(msg.header), "lidar", msg))
        self._pump()

    def _pump(self):
        for meas in self._queue.release(self._now()):
            self._apply(meas)

    # ------------------------------------------------------------------------ filter
    def _ego_in_lidar(self, t):
        tw = self._twist.at(t)
        if tw is None:
            return None, None
        v = frames.ego_to_lidar([[tw.vx, tw.vy]], correction_deg=self._ego_yaw_deg)[0]
        return tw, v

    def _ego_accel_in_lidar(self, t, tw, v_lidar):
        """Inertial ego acceleration in lidar_tc at ``t``, or None. For the radar lag model only.

        Body-frame velocity differenced over ACCEL_DIFF_S, plus omega x v for the rotation of the
        frame. The earlier sample is only read from inside the buffered span, so it never counts as
        held or starved odometry. Lever-arm terms (omega^2 L, alpha L) are a few cm/s^2 and ignored.
        """
        if not self._twist.covers(t - ACCEL_DIFF_S):
            return None
        tw0 = self._twist.at(t - ACCEL_DIFF_S)
        if tw0 is None:
            return None
        v0 = frames.ego_to_lidar([[tw0.vx, tw0.vy]], correction_deg=self._ego_yaw_deg)[0]
        w = tw.omega
        return (np.asarray(v_lidar) - np.asarray(v0)) / ACCEL_DIFF_S + w * np.array([-v_lidar[1], v_lidar[0]])

    def _dt_summary(self):
        """Per sensor: how many measurements could not advance the clock, and the median step.

        A stream that is systematically behind the other cannot be predicted to, so the state is
        only moved by its own updates -- which is what a track frozen in range looks like.
        """
        out = []
        for k, v in self._dt_stats.items():
            out.append((k, len(v), 1000.0 * float(np.median(v)) if v else 0.0))
        return out

    def _apply(self, meas: Measurement):
        t = meas.stamp
        if self._last_t is None:
            self._last_t = t
        dt = t - self._last_t
        # A measurement whose stamp does not advance the clock cannot be predicted to, so the
        # state moves only by its own update. Counted per sensor: a stream systematically behind
        # the other is exactly what a track frozen in range looks like.
        key = "camera" if meas.sensor == "camera_lidar" else "radar"
        self._dt_stats.setdefault(key, []).append(dt)
        del self._dt_stats[key][:-2000]
        if dt <= 0.0:
            self._dt_nonpos[key] = self._dt_nonpos.get(key, 0) + 1
        if dt < -REWIND_S:
            # Everything held belongs to a different stretch of road, and since the clock never
            # rewinds (below), nothing would ever be predicted again -- the tracks would crawl
            # along on updates alone, which is exactly how a looping replay looked.
            self.get_logger().warning(
                f"time jumped back {-dt:.1f} s ({self._last_t:.3f} -> {t:.3f}): bag rewind. "
                f"Dropping {len(self._store.tracks)} tracks and the odometry buffer.")
            self._store = self._new_store()
            self._twist = TwistBuffer(duration=8.0)
            self._odom_frame.reset()
            self._last_t = t
            self._rewinds += 1
            self._dt_stats.clear()
            self._dt_nonpos.clear()
            return
        if dt > 0.0:
            inc = self._twist.increment(self._last_t, t)
            if inc is None:
                # Odometry cannot cover this step. Stop predicting rather than extrapolate a
                # stale twist across every track at once -- but say so, loudly and rate
                # limited. Silently skipping every measurement is indistinguishable from a
                # quiet scene, which is exactly how this went unnoticed the first time.
                self._skipped_no_odom += 1
                # The fixed frame cannot span the gap, so positions on either side of it are not
                # comparable.
                self._odom_frame.reset()
                for tr in self._store.tracks:
                    tr.cluster_history = None
                self._last_t = max(self._last_t, t)
                now = self._now()
                if self._last_odom_warn is None or now - self._last_odom_warn > 5.0:
                    self._last_odom_warn = now
                    self.get_logger().warning(
                        f"no odometry covering [{self._last_t:.3f}, {t:.3f}] -- skipped "
                        f"{self._skipped_no_odom} measurements so far. Check that "
                        f"'{self._odom_topic}' is being published; the filter cannot predict "
                        "without it.")
                return
            dpsi, d_body = inc
            d_lidar = frames.ego_to_lidar([d_body], correction_deg=self._ego_yaw_deg)[0]
            Q = process_noise(dt, self._sigma_long, self._sigma_lat)
            for tr in self._store.tracks:
                tr.x, tr.P = predict(tr.x, tr.P, dt, dpsi, d_lidar, Q)
            self._odom_frame.advance(self._last_t, t, dpsi, d_lidar)
        # NEVER let the prediction clock run backwards. A measurement released out of capture
        # order -- the camera path is slower than the radar's, and `late` counts hundreds of them
        # per drive -- used to rewind _last_t, so the NEXT measurement predicted across an
        # interval that had already been applied and ego motion was counted twice. Every static
        # object then drifted forward at a fraction of ego speed (measured live: +3.8 m/s,
        # ~35% of ego speed) and the box visibly trailed the detection between camera frames.
        self._last_t = max(self._last_t, t)

        if meas.sensor == "camera_lidar":
            self._apply_camera(meas.payload, t)
        elif meas.sensor == "lidar":
            self._apply_lidar_clusters(meas.payload, t)
        else:
            self._apply_radar(meas.payload, t)

        self._store.prune(t)
        self._store.merge_pass(max_merge_dist=self._merge_max_dist)
        self._store.promote()
        self._publish(meas.payload.header, t)

    def _apply_lidar_clusters(self, msg: Detection3DArray, t):
        """Sustain existing tracks from 360-degree clusters. NEVER births one.

        A cluster has no class and no provenance: a bush, a kerb and a parked car are the same
        shape to it. So the only thing it is trusted to do is say "something is still here", which
        refreshes the track's coast budget and nudges its position. The gate is tight and the
        assignment exclusive, so one cluster cannot feed two tracks.
        """
        tracks = self._store.tracks
        if not msg.detections or not tracks:
            return
        cl = np.array([[d.pose.position.x, d.pose.position.y] for d in msg.detections])
        pairs = associate_clusters(np.array([tr.x[:2] for tr in tracks]), cl)
        for ti, di in pairs:
            tr = tracks[ti]
            y, H, R = lidar_measurement(tr.x[:2], cl[di],
                                        sigma_a=CLUSTER_SIGMA_M, sigma_c=CLUSTER_SIGMA_M)
            tr.x, tr.P, _, applied = kalman_update(tr.x, tr.P, y, H, R,
                                                   gate_chi2=CAMERA_GATE_CHI2,
                                                   position_only=True)
            if applied:
                self._cluster_updates += 1
                tr.hits["lidar"] += 1
                tr.last_update = t
                tr.sensors_ever |= SENSOR_LIDAR
                tr.sensors_this_cycle |= SENSOR_LIDAR
                self._accrue(tr, "lidar", True, True, t)
            if self._cluster_velocity_enable:
                self._apply_cluster_velocity(tr, cl[di], t)
        # NO MISS IS CHARGED. A cluster is evidence of PRESENCE only: the coverage measurement
        # (scripts/lidar_cluster_ab.py --coverage) finds a cluster on an object that is certainly
        # there only 40-70% of the time, depending on sector and range, so "no cluster" says
        # almost nothing about absence. Charging it cost -0.2 log-odds per sweep, -2.0 a second at
        # 10 Hz, and measured on a full replay loop it killed tracks wholesale: median lifetime
        # 2.07 -> 0.31 s and the track count 194 -> 313, because the camera then re-births what
        # the existence decay had just deleted.

    def _cluster_velocity_applies(self, tr) -> bool:
        return tr.class_name() in self._cluster_velocity_classes

    def _apply_cluster_velocity(self, tr, cluster_xy, t):
        """Correct a camera-lost track's velocity from a window of its own clusters.

        The history is filled on association, not on the position update's gate, so a track that has
        drifted still collects the evidence that would correct it. A fit is applied at most once
        per half window, because overlapping windows are not independent measurements.
        """
        if not self._cluster_velocity_applies(tr):
            return
        fixed = self._odom_frame.to_fixed(t, cluster_xy)
        if fixed is None:
            return
        if tr.cluster_history is None:
            tr.cluster_history = ClusterHistory()
        tr.cluster_history.add(t, fixed)
        window = self._cluster_velocity_window
        if tr.last_camera_update is not None and t - tr.last_camera_update <= CAMERA_STALE_S:
            return
        if (tr.last_cluster_velocity_update is not None
                and t - tr.last_cluster_velocity_update < 0.5 * window):
            return
        v_fixed = median_slope_velocity(tr.cluster_history.array(), t, window)
        if v_fixed is None:
            return
        y, H, R = velocity_measurement(tr.x, self._odom_frame.velocity_to_sensor(v_fixed),
                                       self._cluster_velocity_sigma)
        tr.x, tr.P, _, applied = kalman_update(tr.x, tr.P, y, H, R, gate_chi2=CAMERA_GATE_CHI2,
                                               velocity_only=True)
        if applied:
            tr.last_cluster_velocity_update = t
            self._cluster_velocity_updates += 1

    def _apply_camera(self, msg: Detection3DArray, t):
        """Associate, update and birth from one camera+LiDAR measurement array.

        Association is the tested pair: a GLOBAL assignment over Euclidean cost
        (``solve_assignment``), then ``apply_sticky_ids`` overriding it wherever a ByteTrack id
        already owns a track. Both are imported rather than reimplemented -- an earlier version
        of this method open-coded a greedy nearest-neighbour loop, which meant the code under
        test and the code in the node were different.
        """
        dets = list(msg.detections)
        tracks = self._store.tracks
        pairs = []
        if dets and tracks:
            P = np.array([[d.pose.position.x, d.pose.position.y] for d in dets])
            T = np.array([tr.x[:2] for tr in tracks])
            cost = np.linalg.norm(T[:, None, :] - P[None, :, :], axis=2)
            reach = np.full(cost.shape, self._assoc_max_dist)
            if self._sparse_classes:
                sparse = np.array([self._store.is_sparse(tr) for tr in tracks])
                reach[sparse] = min(self._sparse_assoc, self._assoc_max_dist)
            pairs = solve_assignment(cost, cost <= reach)
            # The visual tracker has already solved association in the image with appearance
            # evidence the filter does not have. Its id wins, inside an outer sanity bound
            # that stops a RECYCLED id from teleporting a track across the scene.
            pairs = apply_sticky_ids(
                tracks, dets, pairs,
                sanity_ok=lambda tr, d: float(np.hypot(
                    tr.x[0] - d.pose.position.x, tr.x[1] - d.pose.position.y))
                    <= self._sticky_sanity_dist,
                id_of_track=lambda tr: tr.bytetrack_id,
                id_of_detection=lambda d: d.tracker_id)

        by_det = {di: ti for ti, di in pairs}
        used = {ti for ti, _ in pairs}

        for di, det in enumerate(dets):
            p = np.array([det.pose.position.x, det.pose.position.y])
            ti = by_det.get(di)
            if ti is None:
                tr = Track(np.array([p[0], p[1], 0.0, 0.0]),
                           np.diag([4.0, 4.0, 400.0, 400.0]), t, SENSOR_CAMERA)
                tr.bytetrack_id = det.tracker_id
                tr.vote_class(det.class_name)
                if det.size_measured:
                    tr.size = det.size
                self._store.add(tr)
                continue

            tr = tracks[ti]
            r = float(np.linalg.norm(tr.x[:2]))
            y, H, R = lidar_measurement(tr.x[:2], p,
                                        drop_range=not range_is_trustworthy(r))
            tr.x, tr.P, _, applied, forced = gated_update(
                tr.x, tr.P, y, H, R, gate_chi2=CAMERA_GATE_CHI2,
                consecutive_rejects=tr.consecutive_rejects)
            if applied:
                self._cam_applied += 1
                tr.hits["camera_lidar"] += 1
                tr.last_update = t
                tr.last_camera_update = t
                tr.consecutive_rejects = 0
                if forced:
                    tr.forced_updates += 1
                    self._cam_forced += 1
            else:
                tr.consecutive_rejects += 1
                # Rejected, not absorbed. The along-ray error is a mixture, and an outlier
                # here is the road-adoption population.
                self._cam_rejected += 1
                tr.camera_rejected += 1
            tr.sensors_ever |= SENSOR_CAMERA
            tr.sensors_this_cycle |= SENSOR_CAMERA
            tr.bytetrack_id = det.tracker_id or tr.bytetrack_id
            tr.vote_class(det.class_name)
            tr.last_cam_xy = p.copy()
            if det.size_measured:
                # A measured extent is a LOWER bound -- occlusion only ever makes an object
                # look shorter. Taking a running upper quantile tracks the true extent from
                # below; averaging would bias it low forever.
                if tr.extent_l is None:
                    tr.extent_l = ExtentFilter(float(det.size.x))
                    tr.extent_w = ExtentFilter(float(det.size.y))
                tr.size = Vector3(x=tr.extent_l.update(float(det.size.x)),
                                  y=tr.extent_w.update(float(det.size.y)),
                                  z=float(det.size.z))
                tr.size_measured = True
                tr.yaw, tr.yaw_source = det.yaw, det.yaw_source
            else:
                # A class prior. Keep any genuinely measured extent already on the track
                # rather than overwriting it with a prior.
                if not tr.size_measured:
                    tr.size = det.size
                if tr.yaw_source is None:
                    tr.yaw, tr.yaw_source = det.yaw, det.yaw_source

        # Existence, for EVERY track -- a track the camera did not update is evidence against
        # itself only if the camera could have seen it.
        seen = (in_image([tr.x[:2] for tr in self._store.tracks])
                if self._camera_miss_in_image_only and self._store.tracks else None)
        for k, tr in enumerate(self._store.tracks):
            expected = camera_expected(tr.x[:2]) and (seen is None or bool(seen[k]))
            if expected:
                tr.opportunities["camera_lidar"] += 1
            self._accrue(tr, "camera_lidar", k in used, expected, t)

    def _apply_radar(self, msg: Detection3DArray, t):
        if not msg.detections:
            return
        lidar_frame = "lidar_tc"
        tf = self._lookup(msg.header.frame_id or "delphi_esr_radar", lidar_frame)
        if tf is None:
            return
        R_sl, t_sl = tf
        tw, v_lidar = self._ego_in_lidar(t)
        if tw is None:
            return
        v_ego_s = R_sl @ v_lidar
        a_ego_s = None
        if self._radar_rate_lag_s > 0.0 and self._radar_rate_lag_accel:
            a_lidar = self._ego_accel_in_lidar(t, tw, v_lidar)
            a_ego_s = None if a_lidar is None else R_sl @ a_lidar
        sweep = _Sweep(msg.detections)

        camera_ref = None
        if self._radar_camera_gate:
            # The track's own camera range from the radar origin, if the camera saw it recently.
            camera_ref = [float(np.hypot(*(R_sl @ tr.last_cam_xy + t_sl)))
                          if (tr.last_cam_xy is not None and tr.last_camera_update is not None
                              and t - tr.last_camera_update <= CAMERA_REF_MAX_AGE_S) else None
                          for tr in self._store.tracks]
        pairs, _info = associate_radar(self._store.tracks, sweep, R_sl, t_sl, v_ego_s,
                                       max_azimuth_err_deg=1.0, max_range_err=60.0,
                                       camera_ref=camera_ref, rate_lag_s=self._radar_rate_lag_s,
                                       a_ego_s=a_ego_s)
        matched = {di for _, di in pairs}
        for ti, di in pairs:
            tr = self._store.tracks[ti]
            z_pred, H = radar_h_and_H(tr.x, R_sl, t_sl, v_ego_s,
                                      rate_lag_s=self._radar_rate_lag_s, a_ego_s=a_ego_s)
            rate_sigma = float(np.hypot(RADAR_SIGMA_RANGE_RATE, radar_rate_lag(
                tr.x, R_sl, t_sl, v_ego_s, self._radar_rate_lag_s, a_ego_s=a_ego_s)[1]))
            y = np.array([sweep.range[di] - z_pred[0],
                          sweep.range_rate[di] - z_pred[1],
                          float(wrap_deg(sweep.azimuth[di] - z_pred[2]))])
            tr.x, tr.P, _, applied = kalman_update(tr.x, tr.P, y, H, radar_R(sigma_rate=rate_sigma),
                                                   gate_chi2=RADAR_GATE_CHI2)
            if applied:
                tr.hits["radar"] += 1
                tr.radar_hits += 1
                tr.last_update = t
                tr.last_radar_update = t
                s = float(compensated_range_rate(sweep.range_rate[di], sweep.azimuth[di],
                                                 v_ego_s))
                if abs(s) >= self._store.radar_only_min_speed:
                    tr.moving_hits += 1
            tr.sensors_ever |= SENSOR_RADAR
            tr.sensors_this_cycle |= SENSOR_RADAR
            tr.radar_slot = int(sweep.track_id[di])

        matched_tracks = {ti for ti, _ in pairs}
        for k, tr in enumerate(self._store.tracks):
            p_s = R_sl @ tr.x[:2] + t_sl
            expected = radar_expected(p_s)
            if expected:
                tr.opportunities["radar"] += 1
            if k in matched_tracks:
                s_k = float(compensated_range_rate(
                    sweep.range_rate[dict(pairs)[k]], sweep.azimuth[dict(pairs)[k]], v_ego_s))
                key = ("radar_moving" if abs(s_k) >= self._store.radar_only_min_speed
                       else "radar_static")
                self._accrue(tr, key, True, expected, t)
            else:
                self._accrue(tr, "radar_static", False, expected, t)

        R_ls, t_ls = R_sl.T, -R_sl.T @ t_sl
        for di in range(sweep.range.size):
            if di in matched:
                continue
            s = float(compensated_range_rate(sweep.range_rate[di], sweep.azimuth[di], v_ego_s))
            if not self._store.may_birth_radar_only(s):
                continue
            x0, P0 = init_from_radar(sweep.range[di], sweep.azimuth[di],
                                     sweep.range_rate[di], v_ego_s, R_ls, t_ls)
            tr = Track(x0, P0, t, SENSOR_RADAR)
            tr.radar_slot = int(sweep.track_id[di])
            self._store.add(tr)
            self._store.shadow["radar_only_born"] += 1

    # ------------------------------------------------------------------------ output
    def _publish(self, header, t):
        tw_now = self._twist.at(t)
        omega_now = abs(float(tw_now.omega)) if tw_now is not None else 0.0
        out = FusedObjectArray()
        out.header.stamp = header.stamp
        out.header.frame_id = self._ego_frame
        filtered = self._publish_mode == "filtered"

        for tr in self._store.tracks:
            if not self._store.may_publish(tr):
                continue
            o = FusedObject()
            o.track_id = tr.id
            o.age = tr.age(t)
            o.update_count = sum(tr.hits.values())
            o.class_name = tr.class_name()
            o.score = float(tr.existence)
            src_xy = tr.x[:2] if filtered else tr.last_cam_xy
            if src_xy is None:
                # Radar-only track in passthrough mode: it has no measurement the old pipeline
                # would have produced, so it is not published at all rather than leaking the
                # filter's estimate through a gate that is supposed to be closed.
                continue
            xy = frames.lidar_to_ego([src_xy], correction_deg=self._ego_yaw_deg)[0]
            vxy = frames.lidar_to_ego([tr.x[2:]], correction_deg=self._ego_yaw_deg)[0]
            o.pose.position.x, o.pose.position.y = float(xy[0]), float(xy[1])
            o.pose.orientation.w = 1.0
            if tr.size is not None:
                o.size = tr.size
            o.size_measured = bool(tr.size_measured)
            o.yaw_source = int(tr.yaw_source if tr.yaw_source is not None
                               else FusedObject.YAW_FROM_RAY_DEFAULT)
            o.covariance = ([float(c) for c in np.asarray(tr.P).ravel()]
                            if filtered else [NAN] * 16)
            o.velocity.x, o.velocity.y = ((float(vxy[0]), float(vxy[1])) if filtered
                                          else (0.0, 0.0))
            # Velocity uncertainty the filter cannot see: while the vehicle yaws, an object's
            # bearing sweeps and the LiDAR returns inside its 2D box change, so the measured
            # position moves across the ray and the filter reads it as motion. Measured on a
            # static drive, between-frame jitter goes 0.77 -> 2.99 m/s from straight to turning.
            # Published covariance carries it, and velocity_valid means "distinguishable from
            # standing still", not "the filter is running".
            k = self._turn_velocity_k
            extra = (turn_velocity_sigma(omega_now, float(np.hypot(tr.x[0], tr.x[1])), k)
                     if k > 0.0 else 0.0)
            P_vv = np.asarray(tr.P)[2:, 2:] + np.eye(2) * extra ** 2
            o.velocity_covariance = [float(c) for c in P_vv.ravel()]
            o.velocity_valid = bool(
                filtered and self._twist.newest() is not None
                and (k <= 0.0
                     or velocity_is_significant(tr.x[2:], np.asarray(tr.P)[2:, 2:], extra)))
            # A person nothing has measured the velocity of for 0.5 s has no velocity to claim. The
            # filter still holds the number; it is simply no longer evidence.
            if (o.velocity_valid and self._cluster_velocity_enable
                    and self._cluster_velocity_applies(tr)
                    and not velocity_observed(t, (tr.last_camera_update, tr.last_radar_update,
                                                  tr.last_cluster_velocity_update))):
                o.velocity_valid = False
            o.existence_probability = float(tr.existence)
            o.track_status = tr.published_status()
            o.missed_updates = tr.missed_updates(t)
            o.contributions = int(tr.sensors_ever)
            o.contributions_this_frame = int(tr.sensors_this_cycle)
            o.camera_range_dropped = not range_is_trustworthy(
                float(np.linalg.norm(tr.x[:2])))
            o.camera_updates_rejected = int(tr.camera_rejected)
            o.frame_id = self._ego_frame
            tr.sensors_this_cycle = 0
            out.objects.append(o)

        self._pub.publish(out)
        self._publish_markers(out)
        self._last_publish = self._now()

    def _publish_markers(self, msg: FusedObjectArray):
        arr = MarkerArray()
        # RViz2 scopes DELETEALL to the marker's ns, so each namespace needs its own wipe --
        # with only the box one, arrows of tracks that died or slowed stayed up indefinitely.
        for ns in ("fused_objects", "fused_velocity"):
            clear = Marker()
            clear.header = msg.header
            clear.ns = ns
            clear.action = Marker.DELETEALL
            arr.markers.append(clear)
        for i, o in enumerate(msg.objects):
            mk = Marker()
            mk.header = msg.header
            mk.ns = "fused_objects"
            mk.id = i
            mk.type = Marker.CUBE
            mk.action = Marker.ADD
            mk.pose = o.pose
            mk.scale.x = max(float(o.size.x), 0.1)
            mk.scale.y = max(float(o.size.y), 0.1)
            mk.scale.z = max(float(o.size.z), 0.1)
            # Colour by provenance, so a glance says where each box came from.
            if o.contributions & FusedObject.CONTRIB_RADAR and \
               o.contributions & FusedObject.CONTRIB_CAMERA:
                mk.color.r, mk.color.g, mk.color.b = 0.15, 0.55, 0.95
            elif o.contributions & FusedObject.CONTRIB_RADAR:
                mk.color.r, mk.color.g, mk.color.b = 0.95, 0.65, 0.10
            else:
                mk.color.r, mk.color.g, mk.color.b = 0.15, 0.85, 0.25
            mk.color.a = 0.25 + 0.5 * float(o.existence_probability)
            arr.markers.append(mk)

            # Velocity, drawn as one second of travel. Only the filtered state has one -- in
            # passthrough the velocity is zeroed, so nothing is drawn and the absence is honest.
            v = (float(o.velocity.x), float(o.velocity.y))
            if o.velocity_valid and math.hypot(*v) > 1.0:
                ar = Marker()
                ar.header = msg.header
                ar.ns = "fused_velocity"
                ar.id = i
                ar.type = Marker.ARROW
                ar.action = Marker.ADD
                ar.points = [Point(x=o.pose.position.x, y=o.pose.position.y, z=o.pose.position.z),
                             Point(x=o.pose.position.x + v[0], y=o.pose.position.y + v[1],
                                   z=o.pose.position.z)]
                ar.scale.x, ar.scale.y, ar.scale.z = 0.12, 0.35, 0.4   # shaft, head width, head len
                ar.color.r, ar.color.g, ar.color.b, ar.color.a = 1.0, 1.0, 1.0, 0.9
                arr.markers.append(ar)
        self._markers.publish(arr)

    def _watchdog(self):
        """Publish an empty result once output stops being refreshed.

        Without this a dead upstream leaves the last objects standing in RViz and in planning,
        which reads as current geometry.
        """
        if self._output_timeout <= 0.0 or self._last_publish is None:
            return
        if self._now() - self._last_publish > self._output_timeout:
            empty = FusedObjectArray()
            empty.header.frame_id = self._ego_frame
            self._pub.publish(empty)
            self._publish_markers(empty)
            self._last_publish = self._now()

    def _log_stats(self):
        s = self._store.shadow
        total = self._cam_applied + self._cam_rejected
        rej = 100.0 * self._cam_rejected / total if total else 0.0
        self.get_logger().info(
            f"tracks={len(self._store.tracks)} mode={self._publish_mode} | "
            f"cam applied={self._cam_applied} rejected={self._cam_rejected} ({rej:.1f}%) "
            f"forced={self._cam_forced} | "
            f"radar_only candidates={s['radar_only_candidates']} born={s['radar_only_born']} | "
            f"merged={s['merged']} confirmed={s['confirmed']} | "
            + (f"cluster updates={self._cluster_updates} | " if self._enable_lidar_clusters else "")
            + (f"cluster velocity updates={self._cluster_velocity_updates} | "
               if self._cluster_velocity_enable else "")
            + 
            f"queue={len(self._queue)} late={self._queue.late} "
            f"odom_held={self._twist.held} odom_starved={self._twist.starved} "
            f"skipped_no_odom={self._skipped_no_odom} rewinds={self._rewinds} | "
            + " ".join(f"{k} dt<=0 {self._dt_nonpos.get(k, 0)}/{n} med {ms:+.0f}ms"
                       for k, n, ms in self._dt_summary()))


def main():
    rclpy.init()
    node = ObjectAggregatorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
