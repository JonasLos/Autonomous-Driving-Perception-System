#!/usr/bin/env python3
"""Measure the delphi_esr_radar pose in lidar_tc (x, y, yaw) and the radar stamp lag, from a drive.

    python3 scripts/radar_extrinsic_fit.py collect BAG data.pkl [--lidar-stride 2]
    python3 scripts/radar_extrinsic_fit.py fit data.pkl

Method. Static ESR tracks (range rate consistent with ego motion) are mapped into lidar_tc with a
candidate pose, carried to the lidar sweep's forward-sector time with odom (speed along the
direction of travel, yaw rate), and scored by 2-D distance to the nearest above-ground lidar_tc
return. ICP-style: re-associate, robust least squares (soft L1), shrink the gate. Reported:
fits from two starting poses, a cost scan around the optimum, per-time-block refits (the honest
spread), a stationary-only refit (no motion model and no time offset involved), an azimuth-sign
check, and a time-offset scan on moving frames with the pose held fixed.

z is not observable: the ESR reports no elevation.

`collect` reads the bag with ~/cal_testing/self_cal_tool's McapSource (override with
SELF_CAL_TOOL=...), which streams .mcap.zstd splits without decompressing them to disk and needs
no ROS environment. Needs: /lidar_tc/velodyne_points (PointCloud2 with a per-point `time` field),
/delphi_esr_interface/radar/tracks, /novatel/oem7/odom.

First run (2026-11-30, bluejeep_cal_2026-09-24_16-07-25, 514 s / 4.26 km): see
perception_common/configs.py RADAR_IN_LIDAR_*.
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_common"))
from perception_common.configs import EGO_YAW_IN_LIDAR_DEG, LIDAR_HEIGHT_M  # noqa: E402

LIDAR, RADAR, ODOM = "/lidar_tc/velodyne_points", "/delphi_esr_interface/radar/tracks", "/novatel/oem7/odom"
TRAVEL = np.radians(EGO_YAW_IN_LIDAR_DEG)       # direction of travel in lidar_tc
FWD_SECTOR_LAG = 0.020                           # forward sector is scanned ~20 ms before the stamp


# --------------------------------------------------------------------------------------- collect
def collect(bag, out, stride):
    tool = os.environ.get("SELF_CAL_TOOL", os.path.expanduser("~/cal_testing/self_cal_tool"))
    sys.path.insert(0, os.path.join(tool, "tools"))
    from lib.pointcloud import structured
    from lib.source import McapSource

    odom_t, odom_v, odom_w, radar, sweeps = [], [], [], [], []
    n_lidar, t0 = 0, time.time()

    def ego(t):
        if not odom_t:
            return 0.0, 0.0
        i = min(np.searchsorted(odom_t, t), len(odom_t) - 1)
        return odom_v[i], odom_w[i]

    for rec in McapSource(bag).iter(topics=[LIDAR, RADAR, ODOM], decode=[LIDAR, RADAR, ODOM]):
        m = rec.msg
        if rec.topic == ODOM:
            lv = m.twist.twist.linear
            odom_t.append(rec.t_header)
            odom_v.append(float(np.hypot(lv.x, lv.y)) * (1.0 if lv.x >= 0 else -1.0))
            odom_w.append(float(m.twist.twist.angular.z))
        elif rec.topic == RADAR:
            tr = m.tracks
            radar.append(dict(
                t=rec.t_header or rec.t_log,
                rng=np.array([x.range for x in tr], np.float32),
                az=np.array([x.angle for x in tr], np.float32),
                rr=np.array([x.range_rate for x in tr], np.float32),
                st=np.array([int(getattr(x.track_status, "status", x.track_status)) for x in tr], np.int8),
            ))
        else:
            n_lidar += 1
            if (n_lidar - 1) % stride:
                continue
            s = structured(m)
            x, y, z, tp = (s[k].astype(np.float64) for k in ("x", "y", "z", "time"))
            hz = z + LIDAR_HEIGHT_M
            r = np.hypot(x, y)
            keep = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (hz > 0.3) & (hz < 2.2)
                    & (np.abs(np.arctan2(y, x)) < np.radians(55)) & (r > 1.0) & (r < 120))
            t_ref = rec.t_header - FWD_SECTOR_LAG
            v, w = ego(t_ref)
            x, y = x[keep], y[keep]
            dt = (rec.t_header + tp[keep]) - t_ref
            c, sn = np.cos(w * dt), np.sin(w * dt)       # deskew static points to t_ref
            xr = c * x - sn * y + v * dt * np.cos(TRAVEL)
            yr = sn * x + c * y + v * dt * np.sin(TRAVEL)
            g = np.unique(np.c_[np.round(xr / 0.1), np.round(yr / 0.1)].astype(np.int32), axis=0)
            sweeps.append(dict(t=t_ref, pts=(g * 0.1).astype(np.float32), v=v, w=w))
            if len(sweeps) % 500 == 0:
                print(f"{len(sweeps)} sweeps, {len(radar)} radar frames, {time.time() - t0:.0f} s", flush=True)
    with open(out, "wb") as f:
        pickle.dump(dict(sweeps=sweeps, radar=radar), f)
    print(f"done: {len(sweeps)} sweeps, {len(radar)} radar frames, {len(odom_t)} odom, {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------- fit
def build(data, travel_in_radar_deg, max_pair_dt=0.04, rmin=3.0, rmax=70.0, az_max=45.0, static_tol=0.4):
    """One record per (sweep, nearest radar frame): static radar xy in the radar frame + motion."""
    from scipy.spatial import cKDTree
    radar = data["radar"]
    rt = np.array([f["t"] for f in radar])
    pairs = []
    for s in data["sweeps"]:
        if len(s["pts"]) < 50:
            continue
        f = radar[int(np.argmin(np.abs(rt - s["t"])))]
        if abs(f["t"] - s["t"]) > max_pair_dt or len(f["rng"]) == 0:
            continue
        az = np.radians(f["az"].astype(np.float64))
        rr_static = -s["v"] * np.cos(az - np.radians(travel_in_radar_deg))
        # NB: update_count is a 0/1 flag on this driver, so it is not gated.
        m = ((f["st"] != 0) & (f["rng"] > rmin) & (f["rng"] < rmax) & (np.abs(f["az"]) < az_max)
             & (np.abs(f["rr"] - rr_static) < static_tol))
        if m.any():
            r = f["rng"][m].astype(np.float64)
            pairs.append(dict(xy=np.c_[r * np.cos(az[m]), r * np.sin(az[m])], dt=f["t"] - s["t"],
                              v=s["v"], w=s["w"], t=s["t"], tree=cKDTree(s["pts"])))
    return pairs


def transform(p, pr):
    """Radar xy -> lidar_tc at the sweep's reference time. p = (x, y, yaw_deg, dt_offset)."""
    tx, ty, yaw_deg, dt_off = p
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    q = pr["xy"] @ np.array([[c, s], [-s, c]]) + (tx, ty)
    D = pr["dt"] + dt_off
    ca, sa = np.cos(pr["w"] * D), np.sin(pr["w"] * D)
    return np.c_[ca * q[:, 0] - sa * q[:, 1] + pr["v"] * D * np.cos(TRAVEL),
                 sa * q[:, 0] + ca * q[:, 1] + pr["v"] * D * np.sin(TRAVEL)]


def cost(p, pairs, gate=0.5):
    ds = np.concatenate([pr["tree"].query(transform(p, pr))[0] for pr in pairs])
    return np.mean(np.minimum(ds, gate)), np.mean(ds < gate)


def fit(pairs, p0, fit_dt=True, gates=(3.0, 2.0, 1.2, 0.8, 0.6, 0.5, 0.5, 0.5)):
    from scipy.optimize import least_squares
    p = np.array(p0, float)
    for gate in gates:
        targets, used = [], []
        for pr in pairs:
            dist, idx = pr["tree"].query(transform(p, pr))
            k = dist < gate
            if k.any():
                targets.append(pr["tree"].data[idx[k]])
                used.append((pr, k))
        tg = np.concatenate(targets)

        def res(x):
            pp = x if fit_dt else np.r_[x, p[3]]
            return (np.concatenate([transform(pp, pr)[k] for pr, k in used]) - tg).ravel()

        sol = least_squares(res, p if fit_dt else p[:3], loss="soft_l1", f_scale=0.25)
        p = sol.x if fit_dt else np.r_[sol.x, p[3]]
    r = res(p if fit_dt else p[:3]).reshape(-1, 2)
    return p, len(tg), float(np.median(np.hypot(r[:, 0], r[:, 1])))


def fmt(p, n, med):
    return f"x {p[0]:+.3f}  y {p[1]:+.3f}  yaw {p[2]:+.3f} deg  dt {p[3] * 1e3:+6.1f} ms  (n {n}, median resid {med:.3f} m)"


def run_fit(path, travel_in_radar_deg):
    with open(path, "rb") as f:
        data = pickle.load(f)
    pairs = build(data, travel_in_radar_deg)
    vs = np.array([pr["v"] for pr in pairs])
    print(f"pairs {len(pairs)}, static radar tracks {sum(len(pr['xy']) for pr in pairs)}; "
          f"moving (v>2) {np.sum(vs > 2)}, stopped (v<0.3) {np.sum(np.abs(vs) < 0.3)}")

    best = None
    for name, p0 in (("white-jeep copy (2.915, -0.65, -5.443)", (2.915, -0.65, -5.443, 0.0)),
                     ("Doppler prior (2.6, 0, +0.84)", (2.6, 0.0, 0.84, 0.0))):
        p, n, med = fit(pairs, p0)
        c = cost(p, pairs)[0]
        print(f"start {name:40s} -> {fmt(p, n, med)}  cost {c:.3f}")
        if best is None or c < best[1]:
            best = (p, c)
    best = best[0]

    print("\ncost around the optimum (mean distance truncated at 0.5 m / inlier fraction):")
    for k, name, steps in ((0, "x", (-0.4, -0.2, 0, 0.2, 0.4)), (1, "y", (-0.4, -0.2, 0, 0.2, 0.4)),
                           (2, "yaw", (-2, -1, 0, 1, 2)), (3, "dt", (-0.06, -0.03, 0, 0.03, 0.06))):
        cells = []
        for st in steps:
            q = best.copy()
            q[k] += st
            c, f = cost(q, pairs)
            cells.append(f"{st:+.2f}:{c:.3f}/{f:.2f}")
        print(f"  {name:4s} " + "  ".join(cells))

    print("\nper time block:")
    ts = np.array([pr["t"] for pr in pairs])
    edges = np.quantile(ts, np.linspace(0, 1, 9))
    rows = []
    for b in range(8):
        sub = [pr for pr, t in zip(pairs, ts) if edges[b] <= t <= edges[b + 1]]
        p, n, med = fit(sub, best)
        rows.append(p)
        print(f"  block {b}: {fmt(p, n, med)}  median v {np.median([pr['v'] for pr in sub]):4.1f} m/s")
    rows = np.array(rows)
    print("  median " + "  ".join(f"{k} {np.median(rows[:, i]) * s:+.3f} (sd {rows[:, i].std() * s:.3f})"
                                  for i, k, s in ((0, "x", 1), (1, "y", 1), (2, "yaw", 1), (3, "dt_ms", 1e3))))

    slow = [pr for pr in pairs if abs(pr["v"]) < 0.3]
    moving = [pr for pr in pairs if pr["v"] > 3]
    if len(slow) > 20:
        print("\nstationary frames only (no motion model, no time offset):")
        for name, ps in (("azimuth as reported (left +)", slow),
                         ("azimuth flipped", [dict(pr, xy=pr["xy"] * (1, -1)) for pr in slow])):
            cand = [fit(ps, (best[0], 0.0, y0, 0.0), fit_dt=False) for y0 in (-5.4, best[2])]
            p, n, med = min(cand, key=lambda c: cost(c[0], ps)[0])
            c, f = cost(p, ps)
            print(f"  {name:30s} x {p[0]:+.3f}  y {p[1]:+.3f}  yaw {p[2]:+.3f}  cost {c:.3f}  inliers {f:.2f}  resid {med:.3f}")
            if name.startswith("azimuth as"):
                pose = p[:3]
    else:
        pose = best[:3]
    if moving:
        print("\ntime offset on moving frames (v > 3 m/s), pose held at the stationary fit:")
        print("  " + "  ".join(f"{dt * 1e3:+.0f}ms:{cost((*pose, dt), moving)[0]:.3f}"
                               for dt in np.arange(-0.20, 0.061, 0.02)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("bag")
    c.add_argument("out")
    c.add_argument("--lidar-stride", type=int, default=2)
    f = sub.add_parser("fit")
    f.add_argument("data")
    f.add_argument("--travel-in-radar-deg", type=float, default=-0.24,
                   help="direction of travel in the radar frame, for the static-track gate "
                        "(self_cal_tool estimator 4; blue jeep -0.24)")
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.bag, a.out, a.lidar_stride)
    else:
        run_fit(a.data, a.travel_in_radar_deg)


if __name__ == "__main__":
    main()
