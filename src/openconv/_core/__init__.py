"""The compiled core (design of 2026-11-01): keys, the store of solved weights, and the sites of the plans it covers."""


class Fallback(Exception):  # noqa: N818
    """The core leaves a plan to the Python planner; the message says why."""
