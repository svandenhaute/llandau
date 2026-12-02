"""Profiler traces: parsing Chrome trace JSON into lanes and nested rows, and drawing them on a slide."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from llandau import LIGHT, Deck, R, build
from llandau.trace import LANE_GAP, load

EVENTS = [
    {"ph": "M", "name": "process_name", "pid": 1, "tid": 0, "args": {"name": "python"}},
    {"ph": "M", "name": "thread_name", "pid": 1, "tid": 1, "args": {"name": "main"}},
    {"ph": "M", "name": "process_sort_index", "pid": 0, "tid": 0, "args": {"sort_index": 5}},  # the GPU after the CPU
    {"ph": "M", "name": "thread_name", "pid": 0, "tid": 7, "args": {"name": "stream 7"}},
    # CPU: a step holding an op holding a launch, then a second op
    {"ph": "X", "cat": "user_annotation", "name": "step", "pid": 1, "tid": 1, "ts": 1000.0, "dur": 100.0},
    {"ph": "X", "cat": "cpu_op", "name": "op", "pid": 1, "tid": 1, "ts": 1010.0, "dur": 30.0},
    {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 1020.0, "dur": 5.0},
    {"ph": "X", "cat": "cpu_op", "name": "op", "pid": 1, "tid": 1, "ts": 1040.0, "dur": 20.0},
    # GPU: two kernels one after the other
    {"ph": "X", "cat": "kernel", "name": "kernel", "pid": 0, "tid": 7, "ts": 1030.0, "dur": 10.0},
    {"ph": "X", "cat": "kernel", "name": "kernel", "pid": 0, "tid": 7, "ts": 1040.0, "dur": 80.0},
    # ignored
    {"ph": "s", "id": 1, "pid": 1, "tid": 1, "ts": 1020.0, "name": "ac2g"},
    {"ph": "i", "s": "g", "name": "mark", "pid": 1, "tid": 1, "ts": 1000.0},
]


def write(tmp_path, events=EVENTS):
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}))
    return path


def test_lanes_and_nesting(tmp_path):
    t = load(write(tmp_path))
    assert t["events"] == sum(e["ph"] == "X" for e in EVENTS)
    assert [(name, first, rows) for name, first, rows in t["lanes"]] == [
        ("python / main", 0.0, 3), ("0 / stream 7", 3 + LANE_GAP, 1)]
    assert t["duration"] == 120.0 and t["rows"] == 4 + LANE_GAP
    boxes = t["boxes"][-t["events"]:]  # after the lanes' backgrounds, one per row
    assert len(t["boxes"]) == t["events"] + 4
    rows = {(float(start), float(dur)): float(row) for start, dur, row in boxes[:, :3]}
    assert rows == {(0.0, 100.0): 0, (10.0, 30.0): 1, (20.0, 5.0): 2, (40.0, 20.0): 1,  # nested by depth
                    (30.0, 10.0): 3.5, (40.0, 80.0): 3.5}                              # back to back: one row
    # a label per box, none on the lanes' backgrounds
    assert t["names"] == [""] * 4 + ["step", "op", "cudaLaunchKernel", "op", "kernel", "kernel"]
    # the same name, the same color
    kernels = boxes[boxes[:, 2] == 3.5]
    assert (kernels[0, 3:] == kernels[1, 3:]).all()


def test_processes_are_labeled(tmp_path):
    # the host's process and the GPU's, each over its lanes; the profiler's own span lane: no label
    spans = {"ph": "X", "cat": "Trace", "name": "PyTorch Profiler (0)", "pid": "Spans", "tid": "PyTorch Profiler",
             "ts": 1000.0, "dur": 120.0}
    assert load(write(tmp_path, EVENTS + [spans]))["groups"] == [("main proc", 0.0, 3.0), ("GPU", 3.5, 4.5)]
    # no GPU: the host's still labeled
    cpu = [e for e in EVENTS if e.get("cat") != "kernel"]
    assert load(write(tmp_path, cpu))["groups"] == [("main proc", 0.0, 3.0)]
    # several GPUs: numbered
    second = {"ph": "X", "cat": "kernel", "name": "kernel", "pid": 2, "tid": 7, "ts": 1030.0, "dur": 10.0}
    groups = load(write(tmp_path, EVENTS + [second]))["groups"]
    assert [g[0] for g in groups] == ["main proc", "GPU 0", "GPU 1"]


TRACES = Path("/home/svandenhaute/sandbox/profiling/traces")


@pytest.mark.skipif(not TRACES.is_dir(), reason="the profiling traces are not here")
@pytest.mark.parametrize("mode", ["eager_1pass", "reduce-overhead_1pass"])
@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_launches_join_what_they_launched(mode, phase):
    path = TRACES / mode / f"{phase}.json"
    t = load(path)
    # directly from the JSON: GPU work per correlation, and the host's launches of it
    events = [e for e in json.loads(path.read_text())["traceEvents"] if e.get("ph") == "X"]
    gpu = Counter(e["args"]["correlation"] for e in events
                  if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "correlation" in e.get("args", {}))
    launches = [e for e in events if e.get("cat") == "cuda_runtime" and e.get("args", {}).get("correlation") in gpu]
    linked = [(c, launch) for c, launch in zip(t["correlations"], t["launches"]) if c >= 0]
    assert sum(launch for _, launch in linked) == len(launches) > 0
    assert sum(not launch for _, launch in linked) == sum(gpu[e["args"]["correlation"]] for e in launches)
    # every linked box has its counterpart
    sides = {}
    for c, launch in linked:
        sides.setdefault(c, set()).add(launch)
    assert all(s == {True, False} for s in sides.values())
    if mode.startswith("reduce-overhead"):  # CUDA graphs: one launch, several kernels
        assert any(gpu[e["args"]["correlation"]] > 1 for e in launches if e["name"] == "cudaGraphLaunch")


def test_trace_spans_its_step_and_is_drawn(tmp_path):
    path = write(tmp_path)

    class Profile(Deck):
        theme = LIGHT

        def construct(self):
            self.trace(path, R.body)

    deck = build([Profile])
    assert len(deck.marks) == 1
    image = deck.render(deck.marks[0][0] - 1e-6, 320, 180)
    # the first lane's step box, (0, 100) of 120 µs, along the top of R.body
    inside = image[..., :3].min(axis=2) < 200
    assert inside.mean() > 0.1
    deck.set_trace_window(0, (100.0, 120.0))  # only the long kernel's end is left
    zoomed = deck.render(deck.marks[0][0] - 1e-6, 320, 180)
    assert (zoomed[..., :3].min(axis=2) < 200).mean() < inside.mean()
