"""Run the actual model on the BASELINE harness over the configured tasks.

    python -m gauntlet_tau_harness.run_baseline \
      --config gauntlet_tau_harness/config.yaml \
      --out gauntlet_tau_harness/data/runs/baseline
"""
from .run_common import main

if __name__ == "__main__":
    main("baseline")
