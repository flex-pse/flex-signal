"""flexsignal.viz without matplotlib: it imports, and says how to install it."""

import sys

import pandas as pd
import pytest

import flexsignal as fs
from flexsignal import viz
from flexsignal.viz.saving import slug


@pytest.mark.unit
def test_drawing_without_matplotlib_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    sf = fs.SignalFrame.from_frame(
        pd.DataFrame(
            {"flow": [1.0, 2.0]},
            index=pd.date_range("2025", periods=2, freq="h", tz="UTC"),
        )
    )
    with pytest.raises(fs.SignalConfigError, match=r"flex-signal\[viz\]"):
        sf.plot("flow")


@pytest.mark.unit
def test_configure_changes_only_what_it_is_given(tmp_path):
    old = viz.configure(tmp_path, formats="SVG")
    try:
        now = viz.figure_settings()
        assert now.directory == tmp_path
        assert now.formats == ("svg",)
        assert now.dpi == old.dpi
        assert now.autosave is old.autosave
    finally:
        viz.configure(**vars(old))
    assert viz.figure_settings() == old


@pytest.mark.unit
def test_configure_none_goes_back_to_the_default_directory(tmp_path):
    old = viz.configure(tmp_path)
    try:
        viz.configure(None)
        assert viz.figure_settings().directory is None
        viz.configure(dpi=99)  # leaves the directory alone
        assert viz.figure_settings().directory is None
    finally:
        viz.configure(**vars(old))


@pytest.mark.unit
def test_configure_refuses_no_formats():
    with pytest.raises(fs.SignalConfigError, match="format"):
        viz.configure(formats=[])


@pytest.mark.unit
def test_the_directory_comes_from_the_environment_unless_configured(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("FLEXSIGNAL_FIGURE_DIR", str(tmp_path / "env"))
    assert viz.FigureSettings().resolved_directory == tmp_path / "env"
    assert viz.FigureSettings(directory=tmp_path).resolved_directory == tmp_path
    monkeypatch.delenv("FLEXSIGNAL_FIGURE_DIR")
    assert str(viz.FigureSettings().resolved_directory) == "figures"


@pytest.mark.unit
def test_slug_makes_a_file_name():
    assert slug("steps", "flow cleanup", None, "flow") == "steps_flow-cleanup_flow"
    assert slug("a/b", "") == "a-b"
    assert slug() == "figure"


@pytest.mark.unit
def test_color_cycle_keeps_given_colours_and_fills_the_rest():
    colors = viz.color_cycle(["a", "b", "c"], {"b": viz.PALETTE[0]})
    assert colors["b"] == viz.PALETTE[0]
    assert colors["a"] == viz.PALETTE[1]
    assert colors["c"] == viz.PALETTE[2]
    many = viz.color_cycle([str(i) for i in range(20)])
    assert set(many.values()) == set(viz.PALETTE)
