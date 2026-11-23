#!/bin/bash
# Shared helpers for the scripts that read src/perception_common/topics.yaml
# (play_rosbag.sh, record_rosbag.sh, check_freq.sh). Source it; don't run it.
#
# Parsing uses python3 + PyYAML, which the host and every image already have, rather than yq,
# which is not installed on the vehicle machines. This file was never committed upstream (the
# repo's .gitignore drops every lib/ directory), so the scripts that source it could not run
# from a fresh clone; .gitignore now re-includes scripts/lib/.

# Repository root, from this file's location (scripts/lib/topics.sh).
repo_root() {
    (cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
}

# topics.yaml to use: $TOPIC_FILE if set, else the one in perception_common.
default_topic_file() {
    echo "${TOPIC_FILE:-$(repo_root)/src/perception_common/topics.yaml}"
}

# Returns non-zero (with a message) if the parser is unavailable.
require_topic_tools() {
    if ! python3 -c 'import yaml' 2>/dev/null; then
        echo "[ERROR] python3 with PyYAML is required (apt install python3-yaml)." >&2
        return 1
    fi
}
# Old name, kept so scripts written against the yq version still work.
require_yq() { require_topic_tools; }

# _topics_py FILE MODE [ARG]: the one place that parses YAML.
_topics_py() {
    python3 - "$@" <<'PY'
import sys
import yaml

path, mode = sys.argv[1], sys.argv[2]
arg = sys.argv[3] if len(sys.argv) > 3 else None
with open(path, encoding="utf-8") as f:
    doc = yaml.safe_load(f) or {}

def strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from strings(v)

def lookup(dotted):
    node = doc
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node if isinstance(node, str) else None

if mode == "all_topics":
    for s in strings(doc.get("topics", {})):
        print(s)
elif mode == "category_names":
    print(" ".join((doc.get("categories") or {}).keys()))
elif mode == "category_entries":
    for entry in (doc.get("categories") or {}).get(arg) or []:
        print(entry)
elif mode == "resolve_category":
    cats = doc.get("categories") or {}
    if arg not in cats:
        sys.exit(f"[ERROR] Unknown category '{arg}'. Valid: {' '.join(cats)}")
    bad = []
    seen = set()
    for entry in cats[arg] or []:
        topic = lookup(entry)
        if topic is None:
            bad.append(entry)
        elif topic not in seen:
            seen.add(topic)
            print(topic)
    if bad:
        sys.exit(f"[ERROR] Category '{arg}' has entries that resolve to no topic: {' '.join(bad)}")
elif mode == "internal_topics":
    # Topics the perception containers publish themselves: everything under topics.* except
    # the sensor inputs and the planning/controls stacks, which are not ours.
    for section, node in (doc.get("topics") or {}).items():
        if section in ("raw", "planning", "controls"):
            continue
        for s in strings(node):
            print(s)
elif mode == "bag_topics":
    info = doc.get("rosbag2_bagfile_information") or {}
    for t in info.get("topics_with_message_count") or []:
        print(t["topic_metadata"]["name"])
else:
    sys.exit(f"unknown mode {mode}")
PY
}

# Every topic string under topics: in FILE.
all_topics()        { _topics_py "$1" all_topics; }
# Space-separated category names.
category_names()    { _topics_py "$1" category_names; }
# The raw dotted entries of one category (empty if the category does not exist).
category_entries()  { _topics_py "$1" category_entries "$2"; }
# The topics of one category, one per line. Fails naming any entry that resolves to nothing.
resolve_category()  { _topics_py "$1" resolve_category "$2"; }
# Topics published by the perception containers (see _topics_py).
internal_topics()   { _topics_py "$1" internal_topics; }
# Topic names recorded in a bag's metadata.yaml.
bag_topics()        { _topics_py "$1" bag_topics; }
