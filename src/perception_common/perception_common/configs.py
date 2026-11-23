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
# Height of lidar_tc above the road, in metres. Measured 2026-11-23 by a RANSAC ground-plane fit
# over 79 scans of rosbag2_2026_05_28-14_56_29 (vehicle stationary): median 2.572,
# IQR 2.567-2.576. The white jeep was 2.37.
# The same fit puts the ground at +3.0 deg pitch / -0.8 deg roll in lidar_tc, i.e. the lidar
# is mounted pitched about 3 deg, and that is not corrected anywhere yet.
LIDAR_HEIGHT_M = 2.572

# Yaw of the vehicle's direction of travel inside lidar_tc, in degrees: the lidar_tc -> ego
# rotation. From the vehicle_platform extrinsics.yaml notes (2026-09-24 drive, self_cal_tool
# estimator 2): +0.60 deg. The white jeep was -5.35.
EGO_YAW_IN_LIDAR_DEG = 0.60

# camera_fl height above the road, derived from the two values above.
CAMERA_FL_HEIGHT_M = LIDAR_HEIGHT_M + float(T1[2, 3])  # 2.572 - 0.840 = 1.732
