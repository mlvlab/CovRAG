"""Optional geometry dependencies, loaded only when a retriever needs them."""
import importlib
import os
from pathlib import Path
import sys


def add_external_root(variable):
    root = os.environ.get(variable)
    if root:
        root = str(Path(root).expanduser().resolve())
        if not Path(root).is_dir():
            raise FileNotFoundError(f"{variable} is not a directory: {root}")
        if root not in sys.path:
            sys.path.insert(0, root)


def _vggt_module(name):
    add_external_root("VGGT_ROOT")
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError("Coverage retrieval requires VGGT. Install VGGT separately or set "
                          "VGGT_ROOT to its checkout; see README.md (VGGT installation).") from exc


def load_vggt():
    # Hugging Face model ID or a local save_pretrained directory (not a raw .pt).
    model = _vggt_module("vggt.models.vggt").VGGT
    return model.from_pretrained(os.environ.get("VGGT_CHECKPOINT", "facebook/VGGT-1B"))


def pose_encoding_to_extri_intri(*args, **kwargs):
    return _vggt_module("vggt.utils.pose_enc").pose_encoding_to_extri_intri(*args, **kwargs)
