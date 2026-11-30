"""Vehicle calibration and mounting geometry: BLUE JEEP.

Single source of truth for the stack. Camera values are copied from the vehicle's own
calibration files, the same ones the sensor drivers load:

    ros_drivers/src/vehicle_platform/config/camera_fl.intrinsics.yaml
    ros_drivers/src/vehicle_platform/config/extrinsics.yaml
    Calibration Anywhere (Main Street Autonomy), log TAMU.Jeep_GC.Blue_Jeep.2026-10-28.16-25-44.01

If the vehicle is recalibrated, update this file from those two files. The white-jeep values
this file used to hold were removed when the stack moved to the blue jeep (2026-11-23).
"""
import numpy as np

# camera_fl image size (image_width / image_height of camera_fl.intrinsics.yaml).
CAMERA_FL_IMAGE_WH = (2064, 1544)

# camera_fl intrinsics: projection_matrix of camera_fl.intrinsics.yaml.
# The nodes subscribe to the unrectified /camera_fl/image, so this ignores distortion.
# The principal point is NOT the image centre (2*cx = 2077 > 2064), so never derive the image
# size from it without capping at CAMERA_FL_IMAGE_WH.
PROJ = np.array(
    [
        [3492.5559897029366, 0, 1038.3155302488019, 0],
        [0, 3465.8402915524457, 780.05616482036146, 0],
        [0, 0, 1, 0],
    ]
)

# camera_fl pose in lidar_tc (maps camera-optical coordinates into lidar_tc), from the
# extrinsics.yaml camera_fl entry, parent lidar_tc:
#   [x, y, z, qx, qy, qz, qw] = [1.355936, 0.363210, -0.840351, -0.522801, 0.482731, -0.502994, 0.490557]
# The rotation is the standard unit-quaternion matrix. That conversion reproduces the
# previous white-jeep matrix from its own quaternion to 4e-8.
T1 = np.array(
    [
        [ 0.0279356, -0.0112500,  0.9995457,  1.355936],
        [-0.9982390, -0.0526477,  0.0273058,  0.363210],
        [ 0.0523174, -0.9985490, -0.0127002, -0.840351],
        [ 0.0,        0.0,        0.0,        1.0],
    ]
)

# Mounting geometry not covered by the MSA calibration (vehicle_platform publishes
# lidar_tc -> base_link as identity).
#
# lidar_tc mount relative to the road and the direction of travel. All four come from the blue
# jeep calibration drive bluejeep_cal_2026-09-24_16-07-25 (514 s, 4.26 km, RTK-fixed), measured
# by ~/cal_testing/self_cal_tool (docs/FINDINGS_bluejeep_2026-09-24.md) -- the same run the
# vehicle_platform extrinsics.yaml notes cite for +0.60 deg.
#
# Height of lidar_tc above the road, in metres: estimator 1 (ground plane), calm sweeps
# 2.396-2.399, all sweeps 2.416. The white jeep was 2.37. (A fit on the parked
# rosbag2_2026_05_28 apron gives 2.572 m with +3.0 deg pitch: that spot's ground, not the mount.)
LIDAR_HEIGHT_M = 2.40

# Mount roll/pitch of lidar_tc against a level road, degrees (estimator 1, separated from road
# camber +0.37 / grade -0.05 deg on an out-and-back leg 6 m apart). Small; documented here, not
# applied by any node yet.
LIDAR_MOUNT_ROLL_DEG = -0.97
LIDAR_MOUNT_PITCH_DEG = 0.20

# Yaw of the vehicle's direction of travel inside lidar_tc, in degrees: the lidar_tc -> ego
# rotation (estimator 2, --voxel 0.1, se 0.005; flat across heading and speed). The white jeep
# was -5.35.
EGO_YAW_IN_LIDAR_DEG = 0.60

# camera_fl height above the road, derived from the two values above.
CAMERA_FL_HEIGHT_M = LIDAR_HEIGHT_M + float(T1[2, 3])  # 2.40 - 0.840 = 1.560

# delphi_esr_radar pose in lidar_tc, MEASURED 2026-11-30 on bluejeep_cal_2026-09-24_16-07-25 by
# scripts/radar_extrinsic_fit.py: static (Doppler-consistent) ESR tracks registered against
# above-ground lidar_tc returns, ICP-style, 32k tracks over 2182 sweep pairs.
#   x, y, yaw  stationary frames (no motion model): 2.85, -0.07, +0.80 deg; moving frames at the
#              best time offset: 2.71-2.96, -0.19, +0.86-0.88 deg. Azimuth-flipped fit is clearly
#              worse (inliers 0.17 vs 0.39), so the driver's left-positive azimuth holds.
#   yaw        independently +0.84 deg = travel in lidar_tc (+0.60) - travel in the radar frame
#              (-0.24, self_cal_tool estimator 4, radar Doppler only).
#   z          NOT observable (the ESR reports no elevation); -1.974 is the white jeep's survey,
#              which puts the radar 0.43 m above the road here.
# Runtime consumers read the pose from /tf_static (vehicle_platform extrinsics.yaml), not from
# here: as of 2026-11-30 that file still carries the white jeep's [2.915, -0.65, -1.974, yaw
# -5.443 deg], ~6.3 deg off. This is the value to put there:
#   delphi_esr_radar: [2.85, -0.10, -1.974, 0.0, 0.0, 0.007330, 0.999973]
RADAR_IN_LIDAR_XY_M = (2.85, -0.10)
RADAR_IN_LIDAR_YAW_DEG = 0.84
RADAR_IN_LIDAR_Z_M = -1.974  # unmeasured, white jeep value

# ESR track stamps lag the measurement: on moving frames the radar/lidar match is best with the
# radar data ~0.10-0.12 s older than its stamp (relative to the lidar forward sector, which is
# scanned 0.02 s before the sweep stamp). For radar_fusion_node that is radar_stamp_offset
# ~ -0.08 s. Recorded, NOT applied: the node default stays 0.0 until a replay A/B shows it helps.
RADAR_STAMP_LAG_S = 0.10
