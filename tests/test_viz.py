"""Smoke tests for the summary figures: each function writes a non-empty PNG from small synthetic inputs.

Local: no recorded games or results are needed; the inputs mimic the shapes `report.py` and `phases.videos` pass.
Global: catches layout code that crashes (bad shapes, missing keys) before the report phase runs on real results.
"""

import numpy as np
from PIL import Image

from pacneuron import viz


def _png_ok(path):
    assert path.exists() and path.stat().st_size > 1000
    with Image.open(path) as im:  # decodes the header: a truncated or non-PNG file raises here
        assert im.format == "PNG" and min(im.size) > 100


def test_architecture_diagram(tmp_path):
    viz.architecture_diagram(tmp_path / "arch.png")
    _png_ok(tmp_path / "arch.png")


def test_returns_bars(tmp_path):
    rows = [{"agent": a, "label": f"unit {k}", "base": 4000.0, "arm": 3000.0 - 100 * k, "delta": -1000.0 - 100 * k,
             "ci": [-1500.0, -500.0], "n": 50} for a in ("appo_1111", "appo_2222") for k in range(2)]
    viz.returns_bars(rows, tmp_path / "returns.png")
    _png_ok(tmp_path / "returns.png")


def test_summary_card(tmp_path):
    card = {"title": "title", "subtitle": "subtitle", "footer": "footer", "titles": ["a", "b", "c"],
            "h1": {"labels": ["agent", "random"], "values": [0.01, 0.002], "ci": [[0.008, 0.012], [0.0, 0.004]],
                   "caption": "caption"},
            "steer": {"label": "cand", "delta": -0.06, "ci": [-0.08, -0.05], "null": list(np.linspace(-0.01, 0.02, 63)),
                      "q95": 0.013, "xlabel": "Δ", "caption": "caption"},
            "returns": {"labels": ["x", "y"], "delta": [-1000.0, -2000.0], "ci": [[-1500.0, -500.0], [-2500.0, -1500.0]],
                        "caption": "caption"}}
    viz.summary_card(card, tmp_path / "card.png")
    _png_ok(tmp_path / "card.png")


def test_poster(tmp_path):
    img = tmp_path / "panel.png"
    Image.fromarray(np.full((60, 120, 3), 200, np.uint8)).save(img)
    spec = {"title": "title", "authors": "author", "footer": "footer",
            "columns": [[{"heading": "h", "text": ["some text " * 20], "image": img}], [{"heading": "h2", "text": ["t"]}]]}
    viz.poster(spec, tmp_path / "poster.png")
    _png_ok(tmp_path / "poster.png")


def test_io_example(tmp_path):
    overlay = {"player": (70, 100), "ghosts": [(10, 20, True), (50, 60, False)], "cell": (5, 6),
               "facts": ["pellets left: 120", "edible ghosts: 1 of 4"]}
    probs = {"unsteered": np.full(9, 1 / 9), "steered": np.r_[0.5, np.full(8, 0.5 / 8)]}
    viz.io_example(np.zeros((210, 160, 3), np.uint8), np.zeros((4, 84, 84), np.uint8), overlay, probs,
                   [str(a) for a in range(9)], tmp_path / "io.png", "title")
    _png_ok(tmp_path / "io.png")
