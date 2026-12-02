"""Profiler traces (Chrome trace JSON, as torch.profiler's export_chrome_trace writes) on a slide.

    class Profile(Deck):
        def construct(self):
            self.trace("traces/decode.json", R.body)   # the next step shows it over R.body

One lane per process and thread (CPU threads, CUDA streams), ordered as Perfetto orders them
(process_sort_index, thread_sort_index); complete events ("ph": "X") are boxes at their start
with their duration, nested ones stacked under the ones containing them, each labeled with its
name (cut to the box) and colored by it: the same op or kernel has the same color everywhere.
In the player the wheel or a pinch zooms the time axis around the cursor, a drag or horizontal
scrolling pans it, and the box under the cursor shows its full name and duration.
Everything else in the file (flows, counters, instant events, other metadata) is ignored.
"""
from __future__ import annotations

import functools
import json
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np

from . import colormaps

__all__ = ["load", "font_file"]

# a lane's background (on light and dark slides)
LANE = (0.5, 0.5, 0.5, 0.12)
# ColorBrewer's Set3: light, distinct colors under dark text, when colorcet is not installed
SET3 = ["#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3", "#fdb462",
        "#b3de69", "#fccde5", "#d9d9d9", "#bc80bd", "#ccebc5", "#ffed6f"]


@functools.cache
def palette() -> np.ndarray:
    """The boxes' colors, picked by name: colorcet's glasbey_light (256 light colors, each far
    from the others), else ColorBrewer's Set3."""
    try:
        return colormaps._lut("glasbey_light")
    except ImportError:
        return colormaps._lut(SET3)


def font_file(family: str) -> str | None:
    """The file of an installed font family (fontconfig), None when not found."""
    if shutil.which("fc-match") is None:
        return None
    found = subprocess.run(["fc-match", "-f", "%{family}\n%{file}", family], capture_output=True, text=True).stdout
    families, _, path = found.partition("\n")
    return path if family in families.split(",") and Path(path).is_file() else None
# empty rows between lanes
LANE_GAP = 0.5
# event categories that tell a GPU's process from the host's
GPU_EVENTS = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation"}
CPU_EVENTS = {"cpu_op", "cuda_runtime", "cuda_driver", "python_function", "user_annotation"}
# the host's calls that launch work on a GPU (cudaLaunchKernel, cudaGraphLaunch, cudaMemcpyAsync, ...)
LAUNCHES = {"cuda_runtime", "cuda_driver"}


def _rank(sort: dict, key: tuple) -> tuple:
    """A process's or thread's place: its sort_index, else its id (numbers before names)."""
    index = sort.get(key, key[-1])
    return (0, index) if isinstance(index, (int, float)) else (1, str(index))


def load(path) -> dict:
    """The trace's boxes as the deck draws them: {"boxes": (n, 7) float32 of start and duration
    (µs from the first event), row, RGBA; "rows": rows in all; "duration": µs; "lanes": (name, first
    row, rows) per lane; "events": the number of complete events; "names": each box's label;
    "groups": (label, first row, end row) per process with a label: "main proc" for the host's,
    "GPU" for a GPU's ("GPU 0", "GPU 1", ... with several); "correlations": per box, the
    correlation id joining a launch on the host to the GPU work it launched (-1: none, or no
    counterpart); "launches": per box, whether it is such a launch}. The first boxes are the
    lanes' backgrounds, one per row (no label, no correlation)."""
    data = json.loads(Path(path).read_text())
    events = data["traceEvents"] if isinstance(data, dict) else data
    names, sort, process_labels = {}, {}, {}
    lanes: dict[tuple, list] = {}
    categories: dict = {}  # pid -> the categories of its events
    for e in events:
        ph = e.get("ph")
        if ph == "M":
            key = (e.get("pid"),) if e["name"].startswith("process") else (e.get("pid"), e.get("tid"))
            if e["name"] in ("process_name", "thread_name"):
                names[key] = e.get("args", {}).get("name", "")
            elif e["name"] in ("process_sort_index", "thread_sort_index"):
                sort[key] = e.get("args", {}).get("sort_index")
            elif e["name"] == "process_labels":
                process_labels[e.get("pid")] = str(e.get("args", {}).get("labels", ""))
        elif ph == "X":
            correlation = e.get("args", {}).get("correlation", -1)
            lanes.setdefault((e.get("pid"), e.get("tid")), []).append(
                (float(e["ts"]), float(e.get("dur", 0.0)), e.get("name", ""), correlation, e.get("cat") in LAUNCHES))
            categories.setdefault(e.get("pid"), set()).add(e.get("cat"))
    if not lanes:
        raise ValueError(f"{path}: no complete events")
    t0 = min(e[0] for lane in lanes.values() for e in lane)
    t1 = max(e[0] + e[1] for lane in lanes.values() for e in lane)
    # correlations with both ends: a launch and what it launched
    ends = {}
    for lane in lanes.values():
        for *_, correlation, launch in lane:
            ends.setdefault(correlation, set()).add(launch)
    joined = {c for c, sides in ends.items() if c != -1 and len(sides) == 2}

    rows, backgrounds, boxes, labels, summary, groups, links = 0.0, [], [], [], [], {}, []
    colors = palette()
    for key in sorted(lanes, key=lambda k: (_rank(sort, k[:1]), _rank(sort, k))):
        # depth: how many boxes still open contain this one (longest first at equal starts)
        stack, placed = [], []
        for ts, dur, name, correlation, launch in sorted(lanes[key], key=lambda e: (e[0], -e[1])):
            while stack and stack[-1] <= ts:
                stack.pop()
            placed.append((ts - t0, dur, len(stack), name))
            links.append((correlation if correlation in joined else -1, launch))
            stack.append(ts + dur)
        depth = 1 + max(d for _, _, d, _ in placed)
        summary.append((f"{names.get((key[0],), key[0])} / {names.get(key, key[1])}", rows, depth))
        backgrounds += [(0.0, t1 - t0, rows + d, *LANE) for d in range(depth)]
        for start, dur, d, name in placed:
            boxes.append((start, dur, rows + d, *colors[zlib.crc32(name.encode()) % len(colors)], 1.0))
            labels.append(name)
        pid = key[0]
        groups[pid] = (groups.get(pid, (rows,))[0], rows + depth)
        rows += depth + LANE_GAP
    gpus = [pid for pid in groups if categories[pid] & GPU_EVENTS]

    def group_label(pid):
        if pid in gpus:
            return "GPU" if len(gpus) == 1 else process_labels.get(pid, f"GPU {gpus.index(pid)}")
        return "main proc" if categories[pid] & CPU_EVENTS else ""
    labeled = [(group_label(pid), *span) for pid, span in groups.items()]
    return {"boxes": np.array(backgrounds + boxes, np.float32), "names": [""] * len(backgrounds) + labels,
            "rows": rows - LANE_GAP, "duration": t1 - t0, "lanes": summary,
            "events": sum(len(v) for v in lanes.values()),
            "groups": [group for group in labeled if group[0]],
            "correlations": [-1] * len(backgrounds) + [c for c, _ in links],
            "launches": [False] * len(backgrounds) + [launch for _, launch in links]}
