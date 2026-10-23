"""CPUs available to this process."""

import os


def available() -> int:
    """Number of CPUs this process may run on (its affinity, e.g. a Slurm allocation)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1
