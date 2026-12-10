"""Where figures are saved: one directory, set once, used by every figure."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from flexsignal.core import SignalConfigError

__all__ = ["FigureSettings", "configure", "figure_settings", "save"]

ENV_DIR = "FLEXSIGNAL_FIGURE_DIR"
"""The environment variable that sets the figure directory, if :func:`configure`
hasn't."""


@dataclass(frozen=True)
class FigureSettings:
    """How and where figures are saved (see :func:`configure`)."""

    directory: Path | None = None
    """Where figures go; None means ``$FLEXSIGNAL_FIGURE_DIR``, else ``./figures``."""
    formats: tuple[str, ...] = ("png",)
    """One file per format, e.g. ``("png", "svg")``."""
    dpi: int = 150
    """Resolution of raster formats."""
    autosave: bool = False
    """Save every figure, under a name made from what it shows."""

    @property
    def resolved_directory(self) -> Path:
        """The directory figures are saved into now."""
        if self.directory is not None:
            return self.directory
        return Path(os.environ.get(ENV_DIR) or "figures")


_settings = FigureSettings()


def figure_settings() -> FigureSettings:
    """Return the current settings."""
    return _settings


_UNCHANGED: Any = object()
"""The default of :func:`configure`'s ``directory``: leave it as it is."""


def configure(
    directory: str | Path | None = _UNCHANGED,
    *,
    formats: str | Sequence[str] | None = None,
    dpi: int | None = None,
    autosave: bool | None = None,
) -> FigureSettings:
    """Set where and how figures are saved, for every figure from now on.

    Only the arguments given change.

    Args:
        directory: The figure directory; it is created when a figure is saved.
            None goes back to the default (``$FLEXSIGNAL_FIGURE_DIR``, else
            ``./figures``).
        formats: ``"png"``, ``"svg"``, ``"pdf"``, ... or several.
        dpi: Resolution of raster formats.
        autosave: Save every figure, even without ``save=``, under a name made
            from what it shows (``stream_flow``, ``steps_flow-cleanup_flow``,
            ...). A figure drawn again overwrites its file.

    Returns:
        The previous settings. ``configure(**vars(old))`` restores them.

    Raises:
        SignalConfigError: If ``formats`` is empty.

    Example:
        >>> from flexsignal import viz
        >>> old = viz.configure("figures/study", formats=["png", "svg"])
        >>> viz.figure_settings().formats
        ('png', 'svg')
        >>> _ = viz.configure(**vars(old))
    """
    global _settings
    old = _settings
    changes: dict[str, Any] = {}
    if directory is not _UNCHANGED:
        changes["directory"] = None if directory is None else Path(directory)
    if formats is not None:
        formats = (formats,) if isinstance(formats, str) else tuple(formats)
        if not formats:
            raise SignalConfigError("give at least one figure format.", field="formats")
        changes["formats"] = tuple(f.lower().lstrip(".") for f in formats)
    if dpi is not None:
        changes["dpi"] = int(dpi)
    if autosave is not None:
        changes["autosave"] = bool(autosave)
    _settings = replace(old, **changes)
    return old


def slug(*parts: object) -> str:
    """Make a file name from parts.

    Example:
        >>> from flexsignal.viz.saving import slug
        >>> slug("steps", "flow cleanup", None, "flow")
        'steps_flow-cleanup_flow'
    """
    text = "_".join(str(p) for p in parts if p not in (None, ""))
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-") or "figure"


def save(
    fig: Any,
    name: str | Path,
    *,
    directory: str | Path | None = None,
    formats: str | Sequence[str] | None = None,
    dpi: int | None = None,
) -> list[Path]:
    """Save a figure into the figure directory, once per format.

    Args:
        fig: A matplotlib figure.
        name: A file name. Without a suffix it is saved once per format; with
            one (``"flow.svg"``) only in that format. Folders in the name
            (``"cleaning/flow"``) are made under the directory; an absolute path
            is used as is.
        directory: Use this directory instead of the configured one.
        formats: Use these formats instead of the configured ones.
        dpi: Use this resolution instead of the configured one.

    Returns:
        The paths written.
    """
    settings = _settings
    base = Path(directory) if directory is not None else settings.resolved_directory
    path = Path(name)
    if not path.is_absolute():
        path = base / path
    if path.suffix:
        targets = [path]
    else:
        fmts = formats if formats is not None else settings.formats
        fmts = (fmts,) if isinstance(fmts, str) else tuple(fmts)
        targets = [path.with_name(f"{path.name}.{f.lstrip('.')}") for f in fmts]
    written = []
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=dpi or settings.dpi, bbox_inches="tight")
        written.append(target)
    return written


def finish(
    fig: Any, save_as: str | Path | bool | None, default: str, *, show: bool = False
) -> Any:
    """Save a figure as a plot function's ``save=`` asks, show it, and return it.

    Args:
        fig: The figure.
        save_as: A name saves under it; True saves under ``default``; False
            doesn't save; None saves under ``default`` only with autosave on.
        default: The name made from what the figure shows.
        show: Call ``plt.show()``, which opens the figure when it is a pyplot
            one (a script with a window backend; see
            :func:`~flexsignal.viz.new_figure`). A notebook's figure isn't, and
            the notebook shows the returned figure itself.
    """
    if save_as is None:
        save_as = _settings.autosave
    if save_as is True:
        save(fig, default)
    elif save_as:
        save(fig, save_as)
    if show:
        _show(fig)
    return fig


def _show(fig: Any) -> None:
    """Show ``fig`` in a window if pyplot manages it; otherwise leave it."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    if getattr(fig, "number", None) in plt.get_fignums():
        plt.show()
