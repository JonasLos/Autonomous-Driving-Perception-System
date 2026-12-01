# Pushing so the other jeep can run it

Code in this repo runs on two vehicles: the white jeep and the blue jeep. Each has its own
computer, and they share code only through GitHub. A change is not finished when it works on the
vehicle you tested it on. It is finished when **a fresh clone on the other computer** can build it and run
the same scripts (`run_marked.sh`, `run_unmarked_v1/v2/v3.sh`, `run_fusion.sh`, ...).

The steps below come from what actually broke when the blue jeep merged the November work.
Each item names the case it comes from.

## Before every push: the checklist

Run these from the repo root. Each one should print nothing, or only what it says is fine.

```bash
# 1. Every submodule commit the superproject points at is on GitHub.
git submodule foreach --quiet \
  'git fetch -q origin; [ -n "$(git branch -r --contains HEAD)" ] || echo "NOT ON GITHUB: $name @ $(git rev-parse --short HEAD)"'

# 2. Nothing the scripts, Dockerfiles or packages need is untracked or git-ignored.
git ls-files --others --exclude-standard scripts docker src config
git ls-files --others --ignored --exclude-standard scripts docker config \
  | grep -vE '__pycache__|\.pyc$'

# 3. No build output or logs are being committed.
git diff --cached --name-only | grep -E '^(build|install[^/]*|log)/'

# 4. No machine-specific paths in the code lines you are adding (docs and comments are fine).
#    BRANCH = the GitHub branch you are pushing to.
git diff -U0 origin/$BRANCH...HEAD -- . ':!*.md' ':!CHANGELOG*' | grep -E '^\+[^+]' \
  | grep -vE '^\+\s*(#|//)' | grep -E '/home/[a-z]+|~/Downloads'
```

Then push with `git push --recurse-submodules=check`. It refuses if a submodule commit is
missing from GitHub. For checks 2 and 4, the right result after any fix is a new commit, not an exception.

## The rules, and the case behind each

### 1. Push submodule commits first, on a named branch

The superproject stores only a commit id for each submodule. If that commit exists only on
one computer, every other clone fails to check the submodule out.

- *Case:* the blue jeep's `Custom_YOLO_ROS` commit `a755ceb` ("updated fusion node logic") was
  never pushed, so the merge had to fetch it from a local path.
- Push inside the submodule (`cd src/<submodule> && git push origin <branch>`) **before** pushing
  the superproject commit that points at it. Use `git push --recurse-submodules=on-demand` to do
  both in order.

### 2. One fix, one commit: merge, do not cherry-pick across branches

- *Case:* the SAM3 RGB fix landed twice on 2026-11-30: as `04ed1f8` on `vehicle_deploy` and as
  `ce53c7d` on `upstream_boundary_fixes`. The two superproject branches then pointed at different
  SAM3 commits with the same content, and merging them conflicts on the submodule pointer.
- Keep one integration branch per repo, both for the superproject and for each submodule. Merge feature
  branches into it. If a fix is needed on two lines, merge the fix branch into both.

### 3. Push when it is tested, not weeks later

- *Case:* commits dated 2026-10-26 to 10-28, including the SphereFormer odometry-thread
  fix, reached GitHub only on 2026-11-30, after the blue jeep had already merged.
- Push the same day the change is verified on the vehicle. An unpushed commit cannot reach the
  other computer.

### 4. If a script needs a file, the file must be in git

- *Case:* the root `.gitignore` has a blanket `lib/` (Python-template leftover), which also
  hides `scripts/lib/`. `perception_stack.sh` was force-added, but `topics.sh` was not, so
  `play_rosbag.sh`, `check_freq.sh` and `record_rosbag.sh` failed on a fresh clone.
- Fixed: `.gitignore` now has `!scripts/lib/`. Never fix a missing file with `git add -f`:
  the file is then tracked, but the next new file in that folder is still ignored. Fix the ignore
  rule instead.

### 5. Every image must build from the Dockerfiles in git

An image on the vehicle that works but cannot be rebuilt from the repo hides missing
dependencies.

- *Case:* `road_boundary_node.py` imports `cv2`, but neither `object_fusion/package.xml` nor
  `Dockerfile.object_fusion` asked for OpenCV. The vehicle's `perception-transform` image
  happened to contain it from an earlier build, but an image built from the current Dockerfiles does not. On the blue
  jeep, `run_unmarked_v3.sh` therefore started a `road_boundary` that died at `import cv2`.
  Fixed in `dc63471`.
- Do not use `pip install` / `apt install` inside a running container or `docker commit` for a lasting change.
  Put it in the Dockerfile, and declare Python imports in `package.xml`.
- Before pushing a change that adds an import, rebuild the affected image with `--no-cache` and
  start the node once.

### 6. Scripts must not depend on one computer's folders or image tags

- *Case:* `run_unmarked_v2.sh` and `v3` require a second checkout at `~/Downloads/ADPS-upstream`
  whose SAM3 submodule is checked out on the `upstream_boundary_fixes` *branch*, plus an image
  tagged `perception-sphereformer:upstream`. All three exist only on the white jeep's computer,
  so both scripts stop at the first check anywhere else.
- Anything machine-specific is an environment variable with a default that works in a
  single fresh checkout. The script's `--help` lists it.
- Now that `upstream_boundary_fixes` is merged, the "branch" SphereFormer and SAM3 are the same
  code as the vehicle ones. The second checkout should be retired rather than kept as a
  requirement.

Running V2/V3 on the blue jeep until that is changed:

```bash
git -C src/SAM3_ROS_NODE checkout -B upstream_boundary_fixes origin/upstream_boundary_fixes
docker tag perception-sphereformer:latest perception-sphereformer:upstream
ADPS_UPSTREAM=$PWD scripts/run_unmarked_v3.sh [--replay BAG]
```

### 7. Never commit one jeep's calibration into shared code

- *Case:* white-jeep numbers were spread through about 15 files: ego yaw −5.35°, lidar height
  2.37 m, radar boresight +0.041°, launch defaults, compose defaults and analysis scripts. Every
  merge from the white jeep would silently put them back on the blue jeep.
- Vehicle geometry lives in one place: `src/perception_common/perception_common/configs.py`.
  Its values are taken from `vehicle_platform/config` and `self_cal_tool`, and the source is cited
  next to each value. Launch files, compose files and nodes import or reference these values and never restate
  the numbers.
- Extrinsics between sensors come from `/tf_static` (vehicle_platform) at run time.
- Values not yet refitted for one vehicle are marked `TODO(<vehicle>)` and not silently copied.
- Next step: select the vehicle with one variable (`VEHICLE=white|blue`), the way
  vehicle_platform's `feature/vehicle-select` branch does for the drivers.

### 8. Big files and host installs stay outside git, so list them

The following are not in git. A fresh clone needs all of them before the scripts run:

| What | Where it goes | How to get it |
|---|---|---|
| SphereFormer weights `model_semantic_kitti.pth` (388 MB) | `src/sphereformer_ros/src/SphereFormer/` or `SPHEREFORMER_CHECKPOINT` | copy from the other vehicle |
| SAM3 model | Hugging Face cache in `$HOME` | downloaded on first start (needs HF login) |
| Host message packages | `~/.local/opt/adps_custom_msgs` | `bash scripts/install_host_custom_msgs.sh` |
| Vehicle drivers, `/tf_static` | `~/ros_drivers` (vehicle_platform) | separate repo |

If you add something to this table, also add it to README.md.

## Last check before pushing a branch the other jeep will use

The only test that catches all of the above:

```bash
cd /tmp && git clone --recurse-submodules -b <branch> \
    https://github.com/JonasLos/Autonomous-Driving-Perception-System adps_fresh && cd adps_fresh
# copy the files from the table above, build the images the scripts use, then:
scripts/run_unmarked_v3.sh --replay <bag> && scripts/play_rosbag.sh <bag>
scripts/run_unmarked_v3.sh --status
```

If this clone cannot run it, neither can the other jeep.
