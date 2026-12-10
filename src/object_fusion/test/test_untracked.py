from types import SimpleNamespace as D

from object_fusion.untracked import UntrackedDetections


def det(name, score, cid=1):
    return D(class_id=cid, class_name=name, score=score, id="")


def test_returns_only_what_the_tracker_dropped():
    u = UntrackedDetections(["cone"])
    a, b = det("cone", 0.61), det("cone", 0.72)
    u.add(5, [a, b])
    assert u.missing(5, [det("cone", 0.72)]) == [a]


def test_two_boxes_with_one_score_are_counted_not_collapsed():
    u = UntrackedDetections(["cone"])
    u.add(5, [det("cone", 0.6), det("cone", 0.6)])
    assert len(u.missing(5, [det("cone", 0.6)])) == 1


def test_other_classes_stay_with_the_tracker():
    u = UntrackedDetections(["cone", "person"])
    u.add(5, [det("train", 0.9, 6), det("person", 0.8, 0)])
    assert [d.class_name for d in u.missing(5, [])] == ["person"]


def test_missing_raw_message_adds_nothing():
    u = UntrackedDetections(["cone"])
    u.add(5, [det("cone", 0.6)])
    assert u.missing(6, []) == []
    assert u.unpaired == 1


def test_off_without_classes_and_buffer_is_bounded():
    off = UntrackedDetections()
    off.add(1, [det("cone", 0.6)])
    assert off.missing(1, []) == [] and off.unpaired == 0
    u = UntrackedDetections(["cone"], keep=3)
    for k in range(10):
        u.add(k, [])
    assert len(u._raw) == 3
