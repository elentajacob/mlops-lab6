# Tell joblib how many cores to use (about half the logical CPUs = physical cores),
# so Windows skips a core-count check that fails and prints a warning.
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) // 2)))
