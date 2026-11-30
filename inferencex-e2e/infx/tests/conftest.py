from hypothesis import HealthCheck, settings

# Derandomized so every CI run explores the same examples and a failure reproduces locally.
settings.register_profile(
    "infx",
    derandomize=True,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("infx")
