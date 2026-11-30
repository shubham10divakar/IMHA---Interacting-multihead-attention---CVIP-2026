"""Make `import imha` work when scripts are run from a fresh checkout (no `pip install -e .`)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def add_config_args(p):
    p.add_argument("--config", required=True, help="YAML config, e.g. configs/plantvillage.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="dotted overrides, e.g. --set data.root=/kaggle/input/pv train.epochs=5")
    return p
