"""Guards perception_common.configs against the vehicle's own calibration files.

configs.py copies camera_fl's intrinsics and its lidar_tc extrinsic from
ros_drivers/src/vehicle_platform/config, the files the sensor drivers and /tf_static are built
from. If the vehicle is recalibrated and configs.py is not updated, LiDAR points stop landing on
the image with no error anywhere. These tests fail when the two disagree.

The vehicle_platform checkout is not in the containers or CI, so everything is skipped when it is
missing. Point VEHICLE_PLATFORM_CONFIG at another config directory to check against it.
"""

import os
from pathlib import Path

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")

from perception_common import configs  # noqa: E402

CONFIG_DIR = Path(os.environ.get(
    "VEHICLE_PLATFORM_CONFIG", Path.home() / "ros_drivers" / "src" / "vehicle_platform" / "config"))
EXTRINSICS = CONFIG_DIR / "extrinsics.yaml"
INTRINSICS = CONFIG_DIR / "camera_fl.intrinsics.yaml"

# The white jeep's radar survey, which vehicle_platform carried for the blue jeep until the radar
# was measured (2026-11-30, scripts/radar_extrinsic_fit.py).
WHITE_RADAR = [2.915, -0.65, -1.974, 0.0, 0.0, -0.047482, 0.998872]

needs_vp = pytest.mark.skipif(not EXTRINSICS.is_file() or not INTRINSICS.is_file(),
                              reason=f"vehicle_platform config not found at {CONFIG_DIR}")


def _pose(value):
    x, y, z, qx, qy, qz, qw = value
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    qx, qy, qz, qw = q / np.linalg.norm(q)
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]
    T[:3, 3] = (x, y, z)
    return T


def _extrinsics():
    return yaml.safe_load(EXTRINSICS.read_text())


@needs_vp
def test_camera_fl_extrinsic_matches_vehicle_platform():
    entry = _extrinsics()["camera_fl"]
    assert entry["parent"] == "lidar_tc"
    np.testing.assert_allclose(configs.T1, _pose(entry["value"]), atol=1e-6)


@needs_vp
def test_camera_fl_intrinsics_match_vehicle_platform():
    data = yaml.safe_load(INTRINSICS.read_text())
    P = np.array(data["projection_matrix"]["data"], dtype=np.float64).reshape(3, 4)
    np.testing.assert_allclose(configs.PROJ, P, rtol=0, atol=1e-9)
    assert tuple(configs.CAMERA_FL_IMAGE_WH) == (data["image_width"], data["image_height"])


@needs_vp
def test_radar_extrinsic_matches_vehicle_platform():
    entry = _extrinsics().get("delphi_esr_radar")
    if entry is None:
        pytest.skip("vehicle_platform has no delphi_esr_radar entry")
    if np.allclose(entry["value"], WHITE_RADAR):
        pytest.skip("vehicle_platform still carries the WHITE jeep's radar pose; the measured blue "
                    "value is in configs.RADAR_IN_LIDAR_* (see the note there)")
    T = _pose(entry["value"])
    np.testing.assert_allclose(T[:2, 3], configs.RADAR_IN_LIDAR_XY_M, atol=0.05)
    yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
    assert abs(yaw - configs.RADAR_IN_LIDAR_YAW_DEG) < 0.1
