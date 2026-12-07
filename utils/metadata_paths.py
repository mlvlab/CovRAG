"""Resolve DL3DV metadata paths without relying on a research-repo symlink."""
from pathlib import Path


def resolve_dl3dv_path(value, data_root, metadata_path_root='data/DL3DV-480P'):
    path = Path(value)
    root = Path(data_root).expanduser().absolute()
    if path.is_absolute() and path.is_relative_to(root):
        return path
    old_root = Path(metadata_path_root)
    if path.is_relative_to(old_root):
        path = path.relative_to(old_root)
    elif path.is_absolute():
        raise ValueError(f'Metadata path {path} is outside dataset.save_dir={root}. '
                         'Set +dataset.metadata_path_root to its original data-root prefix '
                         'to relocate metadata in memory, or regenerate root-relative metadata.')
    if '..' in path.parts:
        raise ValueError(f'Metadata path must stay within data root: {path}')
    return root / path
