"""InferenceX integration with the SRT Slurm orchestrator."""

import yaml

# What binding a recipe to a point raises when the recipe or its inputs are wrong.
BIND_ERRORS = (OSError, KeyError, TypeError, ValueError, yaml.YAMLError)
