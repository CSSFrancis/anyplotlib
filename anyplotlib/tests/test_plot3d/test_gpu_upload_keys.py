"""
tests/test_plot3d/test_gpu_upload_keys.py
=========================================

When a WebGPU 3-D panel re-uploads its buffers and texture.

The uploads are keyed on revision counters that ``draw3d`` bumps when it
decodes new geometry, colours or a new texture, not on the base64 strings
themselves: joining and comparing megabytes of base64 on every frame cost
more than the draw.  A redraw must reuse the GPU buffers; a geometry or
texture change must replace them.
"""
from __future__ import annotations

import json
import pathlib
import tempfile

import numpy as np
import pytest

import anyplotlib as apl
from anyplotlib.embed import esm_path, figure_state
from anyplotlib.tests.conftest import wait_3d_settled


_MOUNT_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<style>html,body{margin:0;padding:0;}</style></head>
<body><div id="host"></div>
<script type="module">
const STATE = __STATE__;
const esmSource = __ESM__;
const blobUrl = URL.createObjectURL(new Blob([esmSource], {type: "text/javascript"}));
import(blobUrl).then(mod => {
  window._api = mod.mount(document.getElementById("host"), STATE, {});
  window._aplReady = true;
}).catch(err => { document.body.textContent = "mount error: " + err; });
</script></body></html>
"""

# Tags each GPU resource the panel holds, so a later read tells which ones
# were replaced: an untagged resource is a new one.
_TAG = """(pid) => {
    const g = window._api.api.panels.get(pid)._gpuObj;
    for (const k of ['posBuf', 'colBuf', 'texture']) if (g[k]) g[k].__tag = true;
}"""
_REPLACED = """(pid) => {
    const g = window._api.api.panels.get(pid)._gpuObj;
    const out = {};
    for (const k of ['posBuf', 'colBuf', 'texture']) if (g[k]) out[k] = !g[k].__tag;
    return out;
}"""


@pytest.fixture
def gpu_page(_pw_gpu_browser):
    pages, paths = [], []

    def _open(fig, panel_id):
        html = (_MOUNT_PAGE
                .replace("__STATE__", json.dumps(figure_state(fig)))
                .replace("__ESM__", json.dumps(esm_path().read_text(encoding="utf-8"))))
        with tempfile.NamedTemporaryFile(suffix=".html", mode="w",
                                         encoding="utf-8", delete=False) as fh:
            fh.write(html)
            paths.append(pathlib.Path(fh.name))
        page = _pw_gpu_browser.new_page()
        pages.append(page)
        page.goto(paths[-1].as_uri())
        page.wait_for_function("() => window._aplReady === true", timeout=20_000)
        wait_3d_settled(page)
        if page.evaluate(
                f"() => window._api.api.panels.get('{panel_id}')._gpu") != "active":
            pytest.skip("the 3-D panel did not activate WebGPU here")
        page.evaluate(_TAG, panel_id)
        return page

    yield _open
    for page in pages:
        page.close()
    for path in paths:
        path.unlink(missing_ok=True)


def _redraw(page, panel_id):
    """A view-only change: the panel draws again with the same geometry."""
    drawn = page.evaluate(f"""() => {{
        const p = window._api.api.panels.get('{panel_id}');
        p.frameTimes.length = 0;
        window._api.patchPanel('{panel_id}', {{ azimuth: 33 }});
        return p.frameTimes.length;
    }}""")
    assert drawn >= 1, "the panel did not draw again"


def _push_geometry(page, fig, plot):
    key = f"panel_{plot._id}_geom"
    page.evaluate("([k, v]) => window._api.set(k, v)", [key, getattr(fig, key)])


def _textured_sphere():
    ra, dec = np.meshgrid(np.linspace(0, 2 * np.pi, 33), np.linspace(1.5, -1.5, 17))
    fig, ax = apl.subplots(1, 1, figsize=(300, 300))
    plot = ax.plot_surface(np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra),
                           np.sin(dec), bounds=((-1, 1),) * 3, gpu=True)
    plot.set_texture(np.full((32, 64, 3), [200, 40, 40], np.uint8))
    return fig, plot


def _points():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-1, 1, (3, 200))
    fig, ax = apl.subplots(1, 1, figsize=(300, 300))
    plot = ax.scatter3d(*xyz, colors=["#ff0000"] * 200, gpu=True)
    return fig, plot


class TestSurface:
    def test_a_redraw_reuses_the_buffers_and_texture(self, gpu_page):
        fig, plot = _textured_sphere()
        page = gpu_page(fig, plot._id)
        _redraw(page, plot._id)
        assert page.evaluate(_REPLACED, plot._id) == {"posBuf": False, "texture": False}

    def test_new_geometry_is_uploaded(self, gpu_page):
        fig, plot = _textured_sphere()
        page = gpu_page(fig, plot._id)
        ra, dec = np.meshgrid(np.linspace(0, 2 * np.pi, 33), np.linspace(1.5, -1.5, 17))
        plot.set_data(0.5 * np.cos(dec) * np.cos(ra), 0.5 * np.cos(dec) * np.sin(ra),
                      0.5 * np.sin(dec))
        _push_geometry(page, fig, plot)
        assert page.evaluate(_REPLACED, plot._id)["posBuf"] is True

    def test_a_new_texture_is_uploaded(self, gpu_page):
        fig, plot = _textured_sphere()
        page = gpu_page(fig, plot._id)
        plot.set_texture(np.full((32, 64, 3), [40, 40, 200], np.uint8))
        _push_geometry(page, fig, plot)
        wait_3d_settled(page)                   # the new image decodes first
        # Until it has, the panel draws on the canvas and lets its GPU objects
        # go, so the buffers are rebuilt as well; only the texture is pinned.
        assert page.evaluate(_REPLACED, plot._id)["texture"] is True


class TestPoints:
    def test_a_redraw_reuses_the_buffers(self, gpu_page):
        fig, plot = _points()
        page = gpu_page(fig, plot._id)
        _redraw(page, plot._id)
        assert page.evaluate(_REPLACED, plot._id) == {"posBuf": False, "colBuf": False}

    def test_new_colours_are_uploaded(self, gpu_page):
        fig, plot = _points()
        page = gpu_page(fig, plot._id)
        plot.set_point_colors(["#00ff00"] * 200)
        _push_geometry(page, fig, plot)
        assert page.evaluate(_REPLACED, plot._id) == {"posBuf": True, "colBuf": True}
