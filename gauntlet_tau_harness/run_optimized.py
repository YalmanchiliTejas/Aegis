"""Run the actual model on the OPTIMIZED harness over the configured tasks.

    python -m gauntlet_tau_harness.run_optimized \
      --config gauntlet_tau_harness/config.yaml \
      --out gauntlet_tau_harness/data/runs/optimized
"""
from .run_common import main

if __name__ == "__main__":
    main("optimized")
