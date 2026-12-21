"""Thread budget for the two Linux CPU inference containers."""

import os
from pathlib import Path


def available_cores() -> int:
    """Count allowed physical cores, limited by whole CPUs in the container."""
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        allowed = range(os.cpu_count() or 1)

    count = len(allowed)
    try:
        # Sibling lists identify a core across sockets, even with partial affinity.
        cores = {
            Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list")
            .read_text()
            .strip()
            for i in allowed
        }
        if "" not in cores:
            count = len(cores)
    except OSError:
        pass

    group = Path("/sys/fs/cgroup")
    try:
        quota, period = (group / "cpu.max").read_text().split()
    except (OSError, ValueError):
        try:
            quota = (group / "cpu/cpu.cfs_quota_us").read_text()
            period = (group / "cpu/cpu.cfs_period_us").read_text()
        except OSError:
            return max(1, count)
    try:
        if int(quota) > 0 and int(period) > 0:
            count = min(count, int(quota) // int(period))
    except ValueError:
        pass  # cgroup v2 reports "max" for unlimited.
    return max(1, count)
