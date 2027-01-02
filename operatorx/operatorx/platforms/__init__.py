import os

# OPERATORX_MODE=counters: every op runs once inside a marker range that ncu / rocprofv3 join
# their counters to, with no timing warmup floors and no throttle retries
COUNTERS = os.environ.get("OPERATORX_MODE") == "counters"
