"""
Tests for InsetAxes — floating overlay inset panels.

Unit tests
----------
Covers:
  - Creation via fig.add_inset()
  - layout_json inset_specs content
  - All four corners
  - Multi-inset stacking (same corner)
  - State transitions (minimize / maximize / restore)
  - Python-side property inset_state
  - _on_event dispatch for on_inset_state_change
  - pcolormesh and 1D insets
  - Invalid corner raises ValueError
  - Figure resize keeps inset fracs correct
  - plot._id registered in _plots_map

Visual regression tests
-----------------------
Pixel-accurate rendering checks for inset panels in a headless Chromium
browser.  Each test renders a deterministic Figure and compares it against
a golden PNG in ``tests/baselines/``.

Generate / refresh baselines::

    uv run pytest tests/test_layouts/test_inset.py --update-baselines -v

Normal CI run (fails on regression)::

    uv run pytest tests/test_layouts/test_inset.py -v
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
import anyplotlib as apl
from anyplotlib.axes import InsetAxes


# ── helpers (unit tests) ──────────────────────────────────────────────────────

def _make_fig():
    fig, ax = apl.subplots(1, 1, figsize=(640, 480))
    ax.imshow(np.zeros((64, 64)))
    return fig


def _inset_spec(fig, plot_id):
    layout = json.loads(fig.layout_json)
    return next(s for s in layout["inset_specs"] if s["id"] == plot_id)


# ── creation ─────────────────────────────────────────────────────────────────

def test_add_inset_returns_inset_axes():
    fig = _make_fig()
    inset = fig.add_inset(0.3, 0.3, corner="top-right", title="T")
    assert isinstance(inset, InsetAxes)


def test_inset_imshow_returns_plot2d():
    from anyplotlib import Plot2D
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3)
    plot  = inset.imshow(np.zeros((32, 32)))
    assert isinstance(plot, Plot2D)


def test_inset_plot_returns_plot1d():
    from anyplotlib import Plot1D
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.2, corner="bottom-left")
    plot  = inset.plot(np.zeros(64))
    assert isinstance(plot, Plot1D)


def test_inset_pcolormesh_returns_plotmesh():
    from anyplotlib import PlotMesh
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3, corner="bottom-right")
    plot  = inset.pcolormesh(np.zeros((8, 8)),
                              np.linspace(0, 1, 9), np.linspace(0, 1, 9))
    assert isinstance(plot, PlotMesh)


# ── layout JSON ──────────────────────────────────────────────────────────────

def test_inset_spec_in_layout_json():
    fig   = _make_fig()
    inset = fig.add_inset(0.25, 0.25, corner="top-left", title="Phase")
    plot  = inset.imshow(np.zeros((32, 32)))

    layout = json.loads(fig.layout_json)
    assert "inset_specs" in layout
    assert len(layout["inset_specs"]) == 1
    spec = layout["inset_specs"][0]
    assert spec["id"]    == plot._id
    assert spec["kind"]  == "2d"
    assert spec["corner"] == "top-left"
    assert spec["title"]  == "Phase"
    assert spec["w_frac"] == pytest.approx(0.25)
    assert spec["h_frac"] == pytest.approx(0.25)
    assert spec["inset_state"] == "normal"


def test_multiple_insets_in_layout():
    fig = _make_fig()
    for corner in ("top-right", "top-left", "bottom-right", "bottom-left"):
        inset = fig.add_inset(0.2, 0.2, corner=corner, title=corner)
        inset.imshow(np.zeros((16, 16)))

    layout = json.loads(fig.layout_json)
    assert len(layout["inset_specs"]) == 4
    corners = {s["corner"] for s in layout["inset_specs"]}
    assert corners == {"top-right", "top-left", "bottom-right", "bottom-left"}


def test_inset_panel_width_height_computed_from_fracs():
    fig = _make_fig()  # 640×480
    inset = fig.add_inset(0.25, 0.30, corner="top-right")
    inset.imshow(np.zeros((32, 32)))

    spec = _inset_spec(fig, inset._plot._id)
    assert spec["panel_width"]  == max(64, round(640 * 0.25))
    assert spec["panel_height"] == max(64, round(480 * 0.30))


def test_inset_registered_in_plots_map():
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3)
    plot  = inset.imshow(np.zeros((32, 32)))
    assert plot._id in fig._plots_map
    assert plot._id in fig._insets_map


# ── stacking (same corner) ───────────────────────────────────────────────────

def test_two_insets_same_corner():
    fig = _make_fig()
    i1  = fig.add_inset(0.25, 0.25, corner="top-right", title="A")
    i1.imshow(np.zeros((32, 32)))
    i2  = fig.add_inset(0.25, 0.25, corner="top-right", title="B")
    i2.imshow(np.zeros((32, 32)))

    layout = json.loads(fig.layout_json)
    tr = [s for s in layout["inset_specs"] if s["corner"] == "top-right"]
    assert len(tr) == 2


# ── state transitions ────────────────────────────────────────────────────────

@pytest.mark.parametrize("method,expected", [
    ("minimize", "minimized"),
    ("maximize", "maximized"),
    ("restore",  "normal"),
])
def test_state_transition(method, expected):
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3)
    plot  = inset.imshow(np.zeros((32, 32)))

    getattr(inset, method)()
    assert inset.inset_state == expected
    assert _inset_spec(fig, plot._id)["inset_state"] == expected


def test_state_idempotent():
    """Calling minimize() twice doesn't trigger an extra _push_layout."""
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3)
    inset.imshow(np.zeros((32, 32)))

    inset.minimize()
    layout_before = fig.layout_json
    inset.minimize()  # already minimized — should be a no-op
    assert fig.layout_json == layout_before


def test_restore_from_minimized():
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3)
    inset.imshow(np.zeros((32, 32)))
    inset.minimize()
    inset.restore()
    assert inset.inset_state == "normal"


def test_maximize_then_restore():
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3)
    inset.imshow(np.zeros((32, 32)))
    inset.maximize()
    assert inset.inset_state == "maximized"
    inset.restore()
    assert inset.inset_state == "normal"


# ── on_inset_state_change event (JS→Python path) ─────────────────────────────

def test_on_event_inset_state_change():
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3)
    plot  = inset.imshow(np.zeros((32, 32)))

    # Simulate a JS button click delivering on_inset_state_change
    fig.event_json = json.dumps({
        "source":     "js",
        "panel_id":   plot._id,
        "event_type": "inset_state_change",
        "new_state":  "minimized",
    })

    assert inset.inset_state == "minimized"
    assert _inset_spec(fig, plot._id)["inset_state"] == "minimized"


def test_on_event_inset_state_restore_via_event():
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3)
    plot  = inset.imshow(np.zeros((32, 32)))
    inset.minimize()

    fig.event_json = json.dumps({
        "source":     "js",
        "panel_id":   plot._id,
        "event_type": "inset_state_change",
        "new_state":  "normal",
    })
    assert inset.inset_state == "normal"


# ── set_geometry (drag / resize state API) ───────────────────────────────────

def test_set_geometry_anchor_updates_state_and_layout():
    """set_geometry(anchor=...) switches to free placement (drops corner) and
    serializes the new anchor into layout_json."""
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3, corner="top-right")
    plot  = inset.imshow(np.zeros((32, 32)))

    ret = inset.set_geometry(anchor=(0.4, 0.15))

    assert ret is inset                        # chaining
    assert inset.anchor == (0.4, 0.15)
    assert inset.corner is None
    spec = _inset_spec(fig, plot._id)
    assert spec["anchor"] == [0.4, 0.15]
    assert spec["corner"] is None


def test_set_geometry_size_updates_fracs_and_panel_px():
    """set_geometry(w_frac/h_frac) updates the size fractions and the derived
    panel_width/height in layout_json."""
    fig   = _make_fig()   # 640x480
    inset = fig.add_inset(0.3, 0.3, anchor=(0.5, 0.1))
    plot  = inset.imshow(np.zeros((32, 32)))

    inset.set_geometry(w_frac=0.4, h_frac=0.25)

    assert inset.w_frac == 0.4
    assert inset.h_frac == 0.25
    spec = _inset_spec(fig, plot._id)
    assert spec["w_frac"] == 0.4
    assert spec["h_frac"] == 0.25
    assert spec["panel_width"]  == max(64, round(640 * 0.4))
    assert spec["panel_height"] == max(64, round(480 * 0.25))


def test_set_geometry_clamps_anchor_and_size():
    """Anchor fractions clamp into [0, 1]; sizes clamp into (0, 1]."""
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3, corner="top-right")
    inset.imshow(np.zeros((32, 32)))

    inset.set_geometry(anchor=(1.5, -0.2), w_frac=2.0, h_frac=-1.0)
    assert inset.anchor == (1.0, 0.0)
    assert inset.w_frac == 1.0
    # negative/zero clamps to the tiny positive floor, not to 0.
    assert 0.0 < inset.h_frac <= 1e-6


def test_set_geometry_partial_leaves_others_unchanged():
    """Omitting a dimension leaves it unchanged; omitting anchor keeps the
    existing placement."""
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.25, anchor=(0.5, 0.1))
    inset.imshow(np.zeros((32, 32)))

    inset.set_geometry(w_frac=0.45)
    assert inset.w_frac == 0.45
    assert inset.h_frac == 0.25          # unchanged
    assert inset.anchor == (0.5, 0.1)    # placement unchanged
    assert inset.corner is None


def test_set_geometry_bad_anchor_raises():
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3, corner="top-right")
    inset.imshow(np.zeros((32, 32)))
    with pytest.raises(ValueError, match="anchor"):
        inset.set_geometry(anchor=(0.1,))          # not a pair
    with pytest.raises(ValueError, match="finite"):
        inset.set_geometry(anchor=(float("nan"), 0.2))
    with pytest.raises(ValueError, match="w_frac"):
        inset.set_geometry(w_frac=float("inf"))


# ── inset_geometry_change event (JS→Python path) ─────────────────────────────

def test_on_event_inset_geometry_change():
    """A simulated JS inset_geometry_change updates the InsetAxes geometry AND
    delivers a figure-level Event carrying inset_id / anchor / w_frac / h_frac."""
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3, corner="top-right")
    plot  = inset.imshow(np.zeros((32, 32)))

    seen = []
    fig.add_event_handler(lambda ev: seen.append(ev), "inset_geometry_change")

    fig._dispatch_event(json.dumps({
        "source":     "js",
        "panel_id":   plot._id,
        "event_type": "inset_geometry_change",
        "anchor":     [0.1, 0.2],
        "w_frac":     0.4,
        "h_frac":     0.3,
    }))

    # Python-side geometry converged.
    assert inset.anchor == (0.1, 0.2)
    assert inset.corner is None
    assert inset.w_frac == 0.4
    assert inset.h_frac == 0.3
    spec = _inset_spec(fig, plot._id)
    assert spec["anchor"] == [0.1, 0.2]

    # Figure-level handler received the geometry.
    assert len(seen) == 1
    ev = seen[0]
    assert ev.event_type == "inset_geometry_change"
    assert ev.inset_id == plot._id
    assert ev.anchor == [0.1, 0.2]
    assert ev.w_frac == 0.4
    assert ev.h_frac == 0.3


def test_on_event_inset_geometry_change_unknown_panel_still_fires():
    """An event for an unregistered inset id fires the figure callback but
    touches no InsetAxes (defensive: host may have removed the inset)."""
    fig = _make_fig()
    seen = []
    fig.add_event_handler(lambda ev: seen.append(ev), "inset_geometry_change")

    fig._dispatch_event(json.dumps({
        "source":     "js",
        "panel_id":   "nope1234",
        "event_type": "inset_geometry_change",
        "anchor":     [0.1, 0.2],
        "w_frac":     0.4,
        "h_frac":     0.3,
    }))
    assert len(seen) == 1
    assert seen[0].inset_id == "nope1234"


def test_inset_geometry_fields_none_on_other_figure_events():
    """The new Event fields default to None for non-geometry figure events."""
    fig = _make_fig()
    seen = []
    fig.add_event_handler(lambda ev: seen.append(ev), "pointer_down")
    fig._dispatch_event(json.dumps({
        "source":           "js",
        "panel_id":         "",
        "event_type":       "pointer_down",
        "figure_background": True,
    }))
    assert len(seen) == 1
    ev = seen[0]
    assert ev.inset_id is None
    assert ev.anchor is None
    assert ev.w_frac is None
    assert ev.h_frac is None


# ── figure resize updates inset dimensions ───────────────────────────────────

def test_resize_updates_inset_panel_size():
    fig   = _make_fig()
    inset = fig.add_inset(0.3, 0.3)
    plot  = inset.imshow(np.zeros((32, 32)))

    fig.fig_width  = 800
    fig.fig_height = 600

    spec = _inset_spec(fig, plot._id)
    assert spec["panel_width"]  == max(64, round(800 * 0.3))
    assert spec["panel_height"] == max(64, round(600 * 0.3))


# ── corner validation ─────────────────────────────────────────────────────────

def test_invalid_corner_raises():
    fig = _make_fig()
    with pytest.raises(ValueError, match="corner"):
        fig.add_inset(0.3, 0.3, corner="centre").imshow(np.zeros((4, 4)))


# ── repr ─────────────────────────────────────────────────────────────────────

def test_repr():
    fig   = _make_fig()
    inset = fig.add_inset(0.28, 0.28, corner="top-right", title="T")
    inset.imshow(np.zeros((32, 32)))
    r = repr(inset)
    assert "InsetAxes" in r
    assert "top-right" in r
    assert "normal" in r


# ─────────────────────────────────────────────────────────────────────────────
# Visual regression tests
# ─────────────────────────────────────────────────────────────────────────────

BASELINES = pathlib.Path(__file__).parent.parent / "baselines"


def _check(name: str, arr: np.ndarray, update: bool) -> None:
    from anyplotlib.tests._png_utils import decode_png, encode_png, compare_arrays

    path = BASELINES / f"{name}.png"

    if update:
        BASELINES.mkdir(exist_ok=True)
        path.write_bytes(encode_png(arr))
        pytest.skip(f"Baseline updated: {path.name}")

    if not path.exists():
        pytest.skip(
            f"No baseline for {name!r} — run with --update-baselines to create it"
        )

    expected = decode_png(path.read_bytes())
    ok, msg = compare_arrays(arr, expected)
    assert ok, f"Visual regression [{name}]: {msg}"


def _main_fig():
    """640×480 figure with a grayscale 64×64 imshow — the inset host."""
    rng = np.random.default_rng(0)
    fig, ax = apl.subplots(1, 1, figsize=(640, 480))
    ax.imshow(rng.uniform(0.0, 1.0, (64, 64)).astype(np.float32))
    return fig


class TestInsetVisual:
    """Pixel-level visual regression tests for the floating inset panel system."""

    # ── single inset, normal state ─────────────────────────────────────────

    def test_inset_normal_2d(self, take_screenshot, update_baselines):
        """2-D inset in top-right corner, normal state."""
        rng = np.random.default_rng(1)
        fig = _main_fig()
        inset = fig.add_inset(0.30, 0.30, corner="top-right", title="Zoom")
        inset.imshow(rng.uniform(0.0, 1.0, (32, 32)).astype(np.float32),
                     cmap="viridis")
        arr = take_screenshot(fig)
        _check("inset_normal_2d", arr, update_baselines)

    def test_inset_minimized(self, take_screenshot, update_baselines):
        """Inset collapsed to title bar only after minimize()."""
        rng = np.random.default_rng(2)
        fig = _main_fig()
        inset = fig.add_inset(0.30, 0.30, corner="top-right", title="Phase")
        inset.imshow(rng.uniform(0.0, 1.0, (32, 32)).astype(np.float32))
        inset.minimize()
        arr = take_screenshot(fig)
        _check("inset_minimized", arr, update_baselines)

    def test_inset_maximized(self, take_screenshot, update_baselines):
        """Inset expanded to ~72 % of figure after maximize()."""
        rng = np.random.default_rng(3)
        fig = _main_fig()
        inset = fig.add_inset(0.30, 0.30, corner="top-right", title="Detail")
        inset.imshow(rng.uniform(0.0, 1.0, (32, 32)).astype(np.float32),
                     cmap="inferno")
        inset.maximize()
        arr = take_screenshot(fig)
        _check("inset_maximized", arr, update_baselines)

    # ── two insets stacked in the same corner ──────────────────────────────

    def test_inset_stacked(self, take_screenshot, update_baselines):
        """Two insets sharing top-right corner stack with constant gap."""
        rng = np.random.default_rng(4)
        fig = _main_fig()
        i1 = fig.add_inset(0.28, 0.25, corner="top-right", title="A")
        i1.imshow(rng.uniform(0.0, 1.0, (32, 32)).astype(np.float32))
        i2 = fig.add_inset(0.28, 0.25, corner="top-right", title="B")
        i2.imshow(rng.uniform(0.0, 1.0, (32, 32)).astype(np.float32),
                  cmap="hot")
        arr = take_screenshot(fig)
        _check("inset_stacked", arr, update_baselines)

    # ── 1-D line inset ─────────────────────────────────────────────────────

    def test_inset_1d(self, take_screenshot, update_baselines):
        """1-D line plot inset in bottom-right corner."""
        rng = np.random.default_rng(5)
        fig = _main_fig()
        inset = fig.add_inset(0.32, 0.22, corner="bottom-right",
                               title="Profile")
        t = np.linspace(0.0, 2 * np.pi, 128)
        inset.plot(np.sin(t) + rng.normal(0, 0.05, 128),
                   color="#4fc3f7", linewidth=1.5)
        arr = take_screenshot(fig)
        _check("inset_1d", arr, update_baselines)

    # ── stacked with one minimized (restack test) ──────────────────────────

    def test_inset_stacked_one_minimized(self, take_screenshot, update_baselines):
        """Two insets in same corner; first minimized — second shifts up."""
        rng = np.random.default_rng(6)
        fig = _main_fig()
        i1 = fig.add_inset(0.28, 0.25, corner="bottom-left", title="Min")
        i1.imshow(rng.uniform(0.0, 1.0, (32, 32)).astype(np.float32))
        i2 = fig.add_inset(0.28, 0.25, corner="bottom-left", title="Normal")
        i2.imshow(rng.uniform(0.0, 1.0, (32, 32)).astype(np.float32),
                  cmap="viridis")
        i1.minimize()
        arr = take_screenshot(fig)
        _check("inset_stacked_one_minimized", arr, update_baselines)



