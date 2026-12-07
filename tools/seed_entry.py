"""Seed before model imports; also serves as the Lightning DDP re-entry point."""
import os
from pathlib import Path
import random
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

if '--cfg' not in sys.argv:
    import numpy as np
    import torch
    seed = int(os.environ.get('COVRAG_SEED', '0'))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

runpy.run_module('main', run_name='__main__')
