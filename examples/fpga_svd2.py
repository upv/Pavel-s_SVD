"""Run from the repository root: python examples/fpga_svd2.py --fraction 8."""
import argparse
import json
from svdlab.fpga_baseline import study

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', nargs=4, type=float, default=[1.1, 0.3, -0.2, 0.7])
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--fraction', type=int, default=12)
    args = parser.parse_args()
    try:
        print(json.dumps(study([args.matrix[:2], args.matrix[2:]], args.width, args.fraction), indent=2, allow_nan=False))
    except ValueError as exc:
        parser.error(str(exc))
