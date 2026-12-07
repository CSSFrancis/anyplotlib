"""
tests/test_electron/test_registry.py
====================================

The Electron bridge's figure registry: registering holds the figure and
observes its traits, and closing the figure releases both, so a host that
opens and closes windows does not keep every figure it ever showed.
"""
from __future__ import annotations

import gc
import weakref

import numpy as np

import anyplotlib as apl
from anyplotlib import _electron


def _figure():
    fig, ax = apl.subplots(1, 1)
    plot = ax.imshow(np.zeros((8, 8)))
    return fig, plot


def test_closing_unregisters(monkeypatch):
    sent = []
    monkeypatch.setattr(_electron, "emit", sent.append)
    fig, plot = _figure()
    fig_id = _electron.register(fig)
    plot.set_data(np.ones((8, 8)))
    assert fig_id in _electron._figures and sent

    fig.close()
    sent.clear()
    plot.set_data(np.zeros((8, 8)))
    assert fig_id not in _electron._figures
    assert fig_id not in _electron._observers
    assert sent == [], "a closed figure still sends updates"


def test_closed_registered_figure_is_collectable(monkeypatch):
    monkeypatch.setattr(_electron, "emit", lambda message: None)

    def make():
        fig, plot = _figure()
        _electron.register(fig)
        fig.close()
        return weakref.ref(fig), weakref.ref(plot)

    fig_ref, plot_ref = make()
    gc.collect()
    assert fig_ref() is None
    assert plot_ref() is None


def test_unregister_is_idempotent():
    fig, _ = _figure()
    fig_id = _electron.register(fig)
    _electron.unregister(fig_id)
    _electron.unregister(fig_id)
    fig.close()                       # its close handler finds nothing left
    assert fig_id not in _electron._figures
