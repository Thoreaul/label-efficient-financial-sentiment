"""One stage of the experiments. Same as ``finsent protocol``.

python scripts/run_protocol.py --config CFG {diagnose,baselines,weak,tune_a,tune_b,tune_budgets,
                                             final,controls,ablations,oracle,report,status}
"""

import sys

from finsent.cli import main

if __name__ == "__main__":
    main(["protocol", *sys.argv[1:]])
