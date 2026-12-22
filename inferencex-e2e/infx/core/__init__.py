"""The facts about a benchmark point that every package reads the same way.

Standard library only, and nothing from the rest of ``infx``. Pure functions and constants over
plain data, with no I/O and no environment reads. A name belongs here once two packages use it.
"""

# Python 3.7 at most. The benchmark workflows run python3 -m infx.results.result_filename, which
# imports this package, on the runner's own Python, and infx/bench imports it in vendor images.
