"""Profiler traces on slides: torch.profiler's export_chrome_trace files, zoomable while presenting
(the wheel zooms the time axis around the cursor, a drag pans it).

    llandau play examples/trace.py          # from the folder that holds traces/
"""
from llandau import *

TRACES = "traces"  # one folder per torch.compile mode, each with decode.json and prefill.json


class Decode(Deck):
    theme = LIGHT

    def construct(self):
        self.title("decode: eager vs max-autotune")
        top, bottom = R.body.vsplit(0.5, gap=0.3)
        self.trace(f"{TRACES}/eager_1pass/decode.json", top)
        self.trace(f"{TRACES}/max-autotune_1pass/decode.json", bottom)


class Prefill(Deck):
    def construct(self):
        self.title("prefill, eager")
        self.trace(f"{TRACES}/eager_1pass/prefill.json")


SLIDES = order(Decode, Prefill)
