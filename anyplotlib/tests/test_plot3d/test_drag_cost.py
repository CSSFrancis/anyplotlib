"""
tests/test_plot3d/test_drag_cost.py
===================================

The work one pointer move does during a 3-D orbit drag.

Each move draws the panel, writes its view state and emits a ``pointer_move``
through ``_emitEvent``, which ends in ``model.save_changes()``.  The iframe
model shim used to re-fire every registered ``change:*`` listener from that
``save_changes()``: the panel's geometry listener re-parsed the whole geometry
JSON (megabytes for a textured sphere) and redrew the panel a second time, on
every move.  ``set()`` already fires the changed key's listeners, so
``save_changes()`` has nothing left to fire.
"""
from __future__ import annotations

import numpy as np

import anyplotlib as apl
from anyplotlib.tests.test_interactive._event_test_utils import (
    _collect_events, _get_events,
)


def _surface():
    fig, ax = apl.subplots(1, 1, figsize=(320, 320))
    x = np.linspace(-1, 1, 40)
    X, Y = np.meshgrid(x, x)
    plot = ax.plot_surface(X, Y, np.exp(-(X ** 2 + Y ** 2)))
    return fig, plot


_CENTRE = """() => {
    const c = [...document.querySelectorAll('canvas')].find(
        x => x.style.position === 'relative' && x.style.display !== 'none');
    const r = c.getBoundingClientRect();
    return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
}"""


def test_one_orbit_move_draws_once_and_never_reparses_geometry(interact_page):
    fig, plot = _surface()
    page = interact_page(fig)
    assert page.evaluate(
        f"() => !!window._aplRenderApi.panels.get('{plot._id}')._geomCache"), \
        "the surface has no geometry channel, so this test pins nothing"
    _collect_events(page)

    box = page.evaluate(_CENTRE)
    page.mouse.move(box["x"], box["y"])
    page.mouse.down()
    page.mouse.move(box["x"] + 5, box["y"])            # the drag is under way
    page.evaluate(f"""() => {{
        const p = window._aplRenderApi.panels.get('{plot._id}');
        window._geomBefore = p._geomCache;
        p.frameTimes.length = 0;
    }}""")
    page.mouse.move(box["x"] + 25, box["y"] + 10)      # exactly one move
    drawn, reparsed = page.evaluate(f"""() => {{
        const p = window._aplRenderApi.panels.get('{plot._id}');
        return [p.frameTimes.length, p._geomCache !== window._geomBefore];
    }}""")
    page.mouse.up()

    assert drawn == 1, f"one pointer move drew the 3-D panel {drawn} times"
    assert not reparsed, "one pointer move re-parsed the panel's geometry"
    assert len(_get_events(page, "pointer_move")) >= 2, \
        "the moves no longer reach the event channel"
