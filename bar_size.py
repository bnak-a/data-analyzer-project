"""The --bar-minutes option shared by the command-line tools.

Bar size is fixed when `simulation` is first imported, because everything (annualization,
strategy windows, simulated days) follows from it. So the tools call choose_bar_size()
before importing anything else. It hands the choice over in the BAR_MINUTES environment
variable, which worker processes inherit.
"""

import argparse
import os

SIZES = (5, 10)


def _add(parser, **kw):
    parser.add_argument("--bar-minutes", type=int, choices=SIZES,
                        help="length of one price bar: 5 (default) or 10 minutes", **kw)


def choose_bar_size(argv=None) -> None:
    """Read --bar-minutes from the command line, if given, ahead of the real parser."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    _add(ap)
    chosen = ap.parse_known_args(argv)[0].bar_minutes
    if chosen:
        os.environ["BAR_MINUTES"] = str(chosen)


def add_bar_option(parser) -> None:
    """Add --bar-minutes to a tool's own parser, for --help and validation."""
    from simulation import BAR_MINUTES

    _add(parser, default=BAR_MINUTES)
