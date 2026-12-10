"""Teacher scores and the label-free weak target. Same as ``finsent targets``.

python scripts/build_targets.py --config configs/local.yaml
"""

import sys

from finsent.cli import main

if __name__ == "__main__":
    main(["targets", *sys.argv[1:]])
