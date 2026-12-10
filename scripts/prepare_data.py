"""Raw CSV -> prepared posts. Same as ``finsent prepare``.

python scripts/prepare_data.py --config configs/local.yaml
"""

import sys

from finsent.cli import main

if __name__ == "__main__":
    main(["prepare", *sys.argv[1:]])
