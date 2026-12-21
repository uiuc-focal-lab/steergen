"""Shared fixtures and the backend-availability guard.

This sits at the repository root rather than under `tests/` so that the per-package suites
inside `src/` see the same example policy as the high-level ones.

A missing Spot or MONA does not fail anything — it silently removes whole suites from the
run, and the past fragment is only ever covered by the tests MONA gates. The session
therefore ends with a loud warning naming what went untested, and `--require-backends`
turns a missing tool into an error for continuous integration.
"""

import os

import pytest
from src.automata.backend import missing_backends

REQUIRE_ENV = "STEERGEN_REQUIRE_BACKENDS"


def pytest_addoption(parser):
    parser.addoption(
        "--slow",
        action="store_true",
        default=False,
        help=("also run tests marked `slow`: the full 30-seed differentials. The default run "
              "keeps every third seed plus the named policies. Run with --slow before any "
              "commit touching offlineProcessor or explain."),
    )
    parser.addoption(
        "--require-backends",
        action="store_true",
        default=False,
        help=("fail instead of skipping when Spot or MONA is missing; also enabled by "
              f"setting {REQUIRE_ENV}=1. Use this in CI, where a green run that quietly "
              "skipped the past fragment is worse than a red one."),
    )


def _required(config) -> str | None:
    """Which switch demanded the backends, so the error can name the right one."""
    if config.getoption("--require-backends"):
        return "--require-backends"
    if os.environ.get(REQUIRE_ENV, "") not in ("", "0", "false", "False"):
        return f"{REQUIRE_ENV}={os.environ[REQUIRE_ENV]}"
    return None


def pytest_collection_modifyitems(config, items):
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="slow: run with --slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def pytest_configure(config):
    missing = missing_backends()
    switch = _required(config)
    if missing and switch:
        detail = "; ".join(f"{s.name} is missing -> {s.remedy}" for s in missing)
        raise pytest.UsageError(
            f"{switch} requires every temporal backend, but {len(missing)} is/are "
            f"unavailable: {detail}"
        )


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    missing = missing_backends()
    if not missing:
        return
    skipped = len(terminalreporter.stats.get("skipped", []))
    write = terminalreporter.write_line
    terminalreporter.section("backend coverage warning", sep="!", red=True, bold=True)
    write(f"{len(missing)} temporal backend(s) unavailable; "
          f"{skipped} test(s) were skipped, not run.")
    for status in missing:
        write(f"  - {status.name} is missing, so {status.covers} was NOT tested.")
        write(f"    remedy: {status.remedy}")
    write("This run can be green while leaving those paths entirely unexercised.")
    write(f"Pass --require-backends (or set {REQUIRE_ENV}=1) to make this an error.")

EXAMPLE = """
policy ConfirmHighTransfer {
  id : String
  sort Money = Real
  sort Channel = { Wire, ACH, Internal }

  register amount : Money
  register path   : String

  event Transfer[↓amount, ↓path](local limit : Money, local ch : Channel)
    well_formed amount > 0 and limit >= 0
                and ch in [Wire, ACH]
                and path in re"/accounts/[0-9]+/transfers"

  eventLabel Transfer[↓amount, ↓path]
    matches Transfer
    when true

  eventLabel HighValueTransfer[↓amount]
    matches Transfer
    when amount > limit

  event Confirmed[↑amount]()
    well_formed true

  eventLabel Confirmed[↑amount]
    matches Confirmed
    when true

  formula G(HighValueTransfer[↓amount] implies F Confirmed[↑amount])
}
"""


@pytest.fixture
def example_source() -> str:
    return EXAMPLE
