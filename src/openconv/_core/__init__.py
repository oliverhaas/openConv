"""The compiled core (design of 2026-11-01): keys, the store of solved weights, and the sites of the plans it covers."""


class Fallback(Exception):  # noqa: N818
    """The core leaves a plan to the Python planner; the message says why."""


class OverBudgetError(Exception):
    """The core H² stops before its exact blocks where it would hold more bytes than its budget; bound is a lower bound
    on those bytes."""

    def __init__(self, bound: int) -> None:
        super().__init__(f"an H² of at least {bound} bytes")
        self.bound = bound
