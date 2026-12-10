"""The YOLO boxes ByteTrack dropped, so the detector can still measure them. ROS-free.

ByteTrack (match_thresh 0.8 with fuse_score, 10 Hz) needs IoU x score >= 0.2 between frames. A cone box
~25 px wide at score 0.6 may then move ~12 px per frame, which the camera (fx ~3500 px) reaches at a yaw
rate of 2 deg/s: in every swerve of 2026-12-08 /yolo/tracking lost all small boxes (5.9 cones per frame
driving straight, 0.7 at 2-4 deg/s) and the second cone was seen too late. Not motion blur: the exposure
was 1.7 ms. ByteTrack simulated on those runs agrees with the recording in 92-100% of frames.

tracking_node republishes the detections it matched with the detection's own class and score (only the
box is smoothed) and the detections' stamp, so class + score identify the rest. Live check 2026-12-08:
150 of 150 messages share a stamp, 1093 of 1093 boxes matched, the raw message always first (9-20 ms).
"""

from __future__ import annotations

import collections


class UntrackedDetections:
    """Keeps recent raw detection lists by stamp; returns the ones a tracking message left out."""

    def __init__(self, classes=(), keep: int = 20):
        #: Only these classes are passed on. Without a tracker id there is no class vote, and a one-frame
        #: truck -> train relabel made a 200 m box (class_vote.py), so vehicles stay with ByteTrack.
        self.classes = frozenset(classes)
        self._raw = collections.OrderedDict()
        self._keep = int(keep)
        self.added = 0
        self.unpaired = 0

    def add(self, stamp, detections) -> None:
        if not self.classes:
            return
        self._raw[stamp] = list(detections)
        while len(self._raw) > self._keep:
            self._raw.popitem(last=False)

    def missing(self, stamp, tracked) -> list:
        """Raw detections of `stamp` that are not in `tracked`, of the passed classes. [] if it never arrived."""
        if not self.classes:
            return []
        raw = self._raw.pop(stamp, None)
        if raw is None:
            self.unpaired += 1
            return []
        left = collections.Counter((d.class_id, d.score) for d in tracked)
        out = []
        for d in raw:
            key = (d.class_id, d.score)
            if left[key] > 0:
                left[key] -= 1
            elif d.class_name in self.classes:
                out.append(d)
        self.added += len(out)
        return out
