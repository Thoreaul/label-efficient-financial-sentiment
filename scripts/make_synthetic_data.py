"""Synthetic CSV with the real export's layout. Same as ``finsent synthetic``.

python scripts/make_synthetic_data.py --out data/synthetic/posts.csv --n 3000
"""

import sys

from finsent.cli import main

if __name__ == "__main__":
    main(["synthetic", *sys.argv[1:]])
