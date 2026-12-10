"""Repo-wide pytest configuration: tier-marker enforcement (mirrors flex-pse)."""

import os

import pytest

TIER_MARKERS = {"unit", "component", "integration"}

# Tests draw figures without a screen. A script with a window backend gets
# pyplot figures (flexsignal.viz.new_figure); tests must not open windows, and
# tutorials run as subprocesses inherit this too.
os.environ.setdefault("MPLBACKEND", "Agg")


def _make_idaes_dirs():
    """Create IDAES's data folders before any pytest worker imports flex-pse.

    Importing IDAES (through flex-pse) creates its data folder by checking that
    it doesn't exist and then making it. Under ``pytest -n auto`` several worker
    processes do that at once, and the losers fail with ``FileExistsError``.
    Making the folders here, with ``exist_ok``, takes the race away. The paths
    follow ``idaes.config.get_data_directory``; nothing is imported.
    """
    if "IDAES_DATA" in os.environ:
        data = os.environ["IDAES_DATA"]
    elif os.name == "nt":
        data = os.path.join(os.environ.get("LOCALAPPDATA", ""), "idaes")
    else:
        data = os.path.join(os.environ.get("HOME", ""), ".idaes")
    if not os.path.isdir(os.path.dirname(data)):
        return  # IDAES itself then runs without a data folder
    for folder in (data, os.path.join(data, "bin"), os.path.join(data, "testing")):
        os.makedirs(folder, exist_ok=True)


_make_idaes_dirs()


FULL_TESTS = os.environ.get("FLEXSIGNAL_FULL_TESTS") == "1"
"""CI's full runs set FLEXSIGNAL_FULL_TESTS=1: every optional library is meant to
be installed there, so a skipped test is a failure, not a quiet pass."""

ALLOWED_MISSING = tuple(
    name.strip()
    for name in os.environ.get("FLEXSIGNAL_ALLOW_MISSING", "").split(",")
    if name.strip()
)
"""Modules a full run may still go without, e.g. ``t0`` (it can't be installed
alongside PyPOTS) or a flex-pse feature only on flex-pse main. A skip whose
reason names one of them stays a skip."""


def _forbidden_skip(report) -> str | None:
    """The reason a skip must fail in a full run, or None if it may stand."""
    if not FULL_TESTS or not report.skipped or hasattr(report, "wasxfail"):
        return None
    reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else ""
    reason = str(reason or report.longrepr)
    if any(
        f"'{name}'" in reason or f" {name} " in f" {reason} "
        for name in ALLOWED_MISSING
    ):
        return None
    return reason


def _fail_the_skip(report, reason: str) -> None:
    report.outcome = "failed"
    report.longrepr = (
        f"skipped in a full test run (FLEXSIGNAL_FULL_TESTS=1): {reason}\n"
        "Install what it needs in this CI job, or add the module to "
        "FLEXSIGNAL_ALLOW_MISSING if it can't be installed there."
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """In a full run, fail a test that skips (see FULL_TESTS)."""
    outcome = yield
    report = outcome.get_result()
    reason = _forbidden_skip(report)
    if reason is not None:
        _fail_the_skip(report, reason)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """In a full run, fail a test module that skips as a whole (importorskip)."""
    outcome = yield
    report = outcome.get_result()
    reason = _forbidden_skip(report)
    if reason is not None:
        _fail_the_skip(report, reason)


def pytest_collection_modifyitems(config, items):
    """Fail collection if any test carries zero or more than one tier marker."""
    errors = []
    for item in items:
        tiers = TIER_MARKERS & {m.name for m in item.iter_markers()}
        if len(tiers) != 1:
            errors.append(
                f"{item.nodeid}: needs exactly one tier marker "
                f"(unit/component/integration), got {sorted(tiers) or 'none'}"
            )
    if errors:
        raise pytest.UsageError("\n".join(errors))
