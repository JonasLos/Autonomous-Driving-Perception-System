"""Brings up the object-fusion stack. Every gate is declared here. The defaults are the measured,
adopted configuration: ground-flagged projection, empty-box drop, depth-jump gate, class vote,
near-field levelling, merge distance bound, radar camera gate, 360-degree clusters (grid, no
lateral crop), camera misses only inside the image, velocity honesty and publish_mode filtered are ON; radar-only birth, extent estimation, centroid
correction and the camera-only fallback are OFF, and so is the road_boundary node (obstacle-robust
twins of the SphereFormer/SAM3 boundaries) until it is measured. docker/Dockerfile.object_fusion and
scripts/run_fusion.sh repeat these defaults and must be kept in step with them.

Substitutions resolve to strings, so each argument is passed through ParameterValue with an
explicit value_type or the nodes reject them -- the same trap radar_fusion.launch.py documents.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# Vehicle geometry comes from the single calibration file (blue jeep).
from perception_common.configs import (CAMERA_FL_HEIGHT_M, EGO_YAW_IN_LIDAR_DEG,
                                       LIDAR_HEIGHT_M)

_FLOAT = {"ego_yaw_correction_deg", "ego_z_offset", "measurement_lag", "sigma_long",
          "sensor_height", "camera_height_m", "assoc_max_dist", "merge_max_dist",
          "sticky_sanity_dist", "turn_velocity_k", "cluster_max_lateral", "cluster_max_range",
          "radar_rate_lag_s", "cluster_velocity_window", "cluster_velocity_sigma",
          "sparse_miss_logodds", "sparse_coast_s", "sparse_assoc_max_dist",
          "ground_max_range",
          "ground_rejection_min_range", "ground_margin",
          "depth_gate_min_m", "depth_gate_range_frac", "class_vote_window_s",
          "levelling_near_range", "max_odom_gap_s",
          "sigma_lat", "output_timeout", "max_pairing_skew", "wait_for_newer",
          "projection_buffer_duration", "min_range", "max_range", "min_amplitude"}
_BOOL = {"enable_radar_only_birth", "enable_extent_estimation", "use_sim_time",
         "cluster_velocity_enable", "radar_rate_lag_accel",
         "enable_centroid_correction", "enable_camera_only_fallback",
         "publish_debug_clouds", "segmentation_empty_fallback", "enable_depth_gate",
         "enable_class_vote", "ground_levelling", "radar_camera_gate", "camera_miss_in_image_only",
         "enable_lidar_clusters", "enable_road_boundary", "road_boundary_occlusion",
         "road_boundary_extraction", "road_boundary_fit", "road_boundary_tracking"}
_INT = {"min_update_count", "ground_min_points"}

_ARGS = {
    "use_sim_time": "false",
    "publish_mode": "filtered",
    "enable_radar_only_birth": "false",
    "enable_extent_estimation": "false",
    "ego_yaw_correction_deg": f"{EGO_YAW_IN_LIDAR_DEG}",
    "ego_z_offset": "0.0",
    "measurement_lag": "0.12",
    "sigma_long": "2.0",
    "sigma_lat": "1.0",
    "output_timeout": "0.5",
    # /odom and /odom_grid are bit-identical in every TWIST component (they differ only in
    # pose yaw, by a constant 1.287 deg of UTM grid convergence) and this stack uses the twist
    # only. /odom is the default because topics.yaml's replay_input category lists it, so it
    # is what play_rosbag.sh actually replays -- defaulting to /odom_grid meant subscribing to
    # a topic no replay published. Override on the vehicle if odom_grid is what runs there.
    "odom_topic": "/novatel/oem7/odom",
    "max_pairing_skew": "0.06",
    "wait_for_newer": "0.06",
    "projection_buffer_duration": "2.0",
    "min_range": "1.0",
    "max_range": "175.0",
    "min_amplitude": "-1e9",
    "min_update_count": "0",
    "radar_frame_override": "delphi_esr_radar",
    # ---- ground-flagged projection (always published; USED only when the detector's
    #      projection_topic points at it) ----
    "ground_backend": "auto",
    "ground_max_range": "120.0",
    "publish_debug_clouds": "false",
    "sensor_height": f"{LIDAR_HEIGHT_M}",
    # Level the near field (< levelling_near_range) by odometry roll/pitch before Patchwork++;
    # beyond it the labels are the unlevelled ones. Measured: see LevelledGroundSegmenter.
    "ground_levelling": "true",
    "levelling_near_range": "25.0",
    "max_odom_gap_s": "0.2",
    "ground_rejection_min_range": "10.0",
    "ground_margin": "0.4",
    # Which projection camera_lidar_detector consumes. /perception/lidar_2d_projection_ground
    # enables ground segmentation (measured better 15-80 m) and with it the empty-box drop; the
    # default since 2026-10-05. /lidar_2d_projection is the rollback.
    "projection_topic": "/perception/lidar_2d_projection_ground",
    "enable_centroid_correction": "false",
    "enable_camera_only_fallback": "false",
    # A box whose returns are ALL ground: publish nothing (false) or use every point (true, the
    # original rule, which put missed cones on road rings).
    "segmentation_empty_fallback": "false",
    # Withhold a one-frame depth outlier per ByteTrack id; never two in a row.
    "enable_depth_gate": "true",
    "depth_gate_min_m": "1.5",
    "depth_gate_range_frac": "0.05",
    # Size/label boxes from the tracker id's 2 s score-weighted majority class (a 2-frame
    # truck -> train relabel made a 200 m box).
    "enable_class_vote": "true",
    "class_vote_window_s": "2.0",
    "camera_height_m": f"{CAMERA_FL_HEIGHT_M:.4f}",
    "assoc_max_dist": "6.0",
    "merge_max_dist": "2.5",
    "radar_camera_gate": "true",
    # The 360-degree LiDAR cluster path: ground_projection publishes the full-sweep non-ground
    # cloud, lidar_cluster_detector clusters it, and the aggregator lets those clusters SUSTAIN
    # existing tracks (never birth). One flag turns the whole chain on.
    "enable_lidar_clusters": "true",
    # How clusters are linked, and how far to the side (ego frame, 0.0 = no crop). Default since
    # 2026-10-20: "grid", no crop -- live at the treeline 22-26 ms/sweep, 10 Hz, 71-82 ms old,
    # and the same replay coverage as "exact". Rollback pair: "exact" + 10.0 (an uncropped exact
    # ran ~115 ms/sweep in trees, too slow). Both settable live on /lidar_cluster_detector.
    "cluster_max_lateral": "0.0",
    "cluster_method": "grid",
    # How far out clusters are made. 120 m since 2026-10-20 (was 60 m): the ceiling set by
    # ground_max_range, beyond which the non-ground input still holds road returns. Live:
    #   ros2 param set /lidar_cluster_detector cluster_max_range 60.0   (the rollback)
    "cluster_max_range": "120.0",
    # Camera misses only inside the image (see object_aggregator_node). ON since 2026-10-08;
    # false is the rollback.
    "camera_miss_in_image_only": "true",
    # Velocity honesty: the extra velocity sigma from a sweeping bearing is k * |omega| * r,
    # and velocity_valid means "distinguishable from standing still". 0.0 is the rollback --
    # no inflation, no significance test, velocity_valid as it was before 2026-09-22.
    "turn_velocity_k": "1.0",
    # False velocity on standing obstacles being passed (2026-11-09). Both OFF until the replay is
    # reported: radar_rate_lag_s models the ESR range-rate lag (0 = off, every track);
    # cluster_velocity_enable fits velocity from LiDAR clusters once the camera has lost a track.
    "radar_rate_lag_s": "0.0",
    # 2026-11-13: also model the lag under ego acceleration. Only acts when radar_rate_lag_s > 0.
    "radar_rate_lag_accel": "true",
    "cluster_velocity_enable": "false",
    "cluster_velocity_window": "1.0",
    "cluster_velocity_sigma": "0.3",
    "cluster_velocity_classes": "person",
    "sticky_sanity_dist": "20.0",
    # 2026-12-08, cones. untracked_classes: boxes of these classes that ByteTrack dropped (small boxes,
    # yaw rate > 2 deg/s) are measured from /yolo/detections. sparse_classes: a missing camera+LiDAR
    # measurement costs less existence, the coast is longer, the association reach shorter. "none" = off.
    "untracked_classes": "cone,person",
    "sparse_classes": "cone",
    "sparse_miss_logodds": "-0.25",
    "sparse_coast_s": "1.0",
    "sparse_assoc_max_dist": "3.0",
    # Obstacle-robust road boundaries on /road_boundary/{sphereformer,sam3}/{left,right}. OFF by
    # default: nothing consumes them until a consumer remaps onto them, and the raw topics are
    # untouched either way. The four steps are separately switchable (also at runtime).
    # Extraction is OFF: no difference on the two road replays, and on wide paved lots (the
    # Aug 25 and selfcal drives) it locked onto arbitrary lateral runs -- 3-6 m jumps.
    "enable_road_boundary": "false",
    "road_boundary_occlusion": "true",
    "road_boundary_extraction": "false",
    "road_boundary_fit": "true",
    "road_boundary_tracking": "true",
}


def _p(name):
    cfg = LaunchConfiguration(name)
    if name in _FLOAT:
        return {name: ParameterValue(cfg, value_type=float)}
    if name in _BOOL:
        return {name: ParameterValue(cfg, value_type=bool)}
    if name in _INT:
        return {name: ParameterValue(cfg, value_type=int)}
    return {name: ParameterValue(cfg, value_type=str)}


def _params(*names):
    out = {}
    for n in names:
        out.update(_p(n))
    return [out]


def generate_launch_description():
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in _ARGS.items()]
    return LaunchDescription(args + [
        Node(package="object_fusion", executable="ego_frame_publisher",
             name="ego_frame_publisher", output="screen",
             parameters=_params("use_sim_time", "ego_yaw_correction_deg", "ego_z_offset")),
        Node(package="object_fusion", executable="ground_projection",
             name="ground_projection", output="screen",
             parameters=_params("use_sim_time", "ground_backend", "ground_max_range",
                                "sensor_height", "publish_debug_clouds", "ground_levelling",
                                "levelling_near_range", "max_odom_gap_s", "odom_topic")
             + [{"publish_nonground": ParameterValue(
                 LaunchConfiguration("enable_lidar_clusters"), value_type=bool)}]),
        Node(package="object_fusion", executable="lidar_cluster_detector",
             name="lidar_cluster_detector", output="screen",
             condition=IfCondition(LaunchConfiguration("enable_lidar_clusters")),
             parameters=_params("use_sim_time", "ego_yaw_correction_deg",
                                "cluster_max_lateral", "cluster_max_range", "cluster_method")),
        Node(package="object_fusion", executable="camera_lidar_detector",
             name="camera_lidar_detector", output="screen",
             parameters=_params("use_sim_time", "max_pairing_skew", "wait_for_newer",
                                "projection_buffer_duration", "enable_extent_estimation",
                                "enable_centroid_correction", "enable_camera_only_fallback",
                                "camera_height_m", "projection_topic",
                                "ground_rejection_min_range", "ground_margin",
                                "segmentation_empty_fallback", "enable_depth_gate",
                                "depth_gate_min_m", "depth_gate_range_frac",
                                "enable_class_vote", "class_vote_window_s", "untracked_classes")),
        Node(package="object_fusion", executable="radar_detector",
             name="radar_detector", output="screen",
             parameters=_params("use_sim_time", "min_range", "max_range", "min_amplitude",
                                "min_update_count", "radar_frame_override")),
        Node(package="object_fusion", executable="object_aggregator",
             name="object_aggregator", output="screen",
             parameters=_params("use_sim_time", "publish_mode", "enable_radar_only_birth",
                                "ego_yaw_correction_deg", "measurement_lag", "sigma_long",
                                "sigma_lat", "output_timeout", "odom_topic",
                                "assoc_max_dist", "merge_max_dist", "radar_camera_gate",
                                "enable_lidar_clusters", "sticky_sanity_dist",
                                "turn_velocity_k", "camera_miss_in_image_only",
                                "radar_rate_lag_s", "radar_rate_lag_accel",
                                "cluster_velocity_enable",
                                "cluster_velocity_window", "cluster_velocity_sigma",
                                "cluster_velocity_classes", "sparse_classes",
                                "sparse_miss_logodds", "sparse_coast_s", "sparse_assoc_max_dist")),
        Node(package="object_fusion", executable="road_boundary",
             name="road_boundary", output="screen",
             condition=IfCondition(LaunchConfiguration("enable_road_boundary")),
             parameters=_params("use_sim_time", "odom_topic", "ego_yaw_correction_deg")
             + [{f"enable_{step}": ParameterValue(LaunchConfiguration(f"road_boundary_{step}"),
                                                  value_type=bool)
                 for step in ("occlusion", "extraction", "fit", "tracking")}]),
    ])
