"""
Shared config loader. Import this everywhere instead of repeating yaml.safe_load.
"""
import yaml
from pathlib import Path

# Cache is keyed by the resolved absolute path
_cache = {}

def _find_project_root() -> Path:
    """Walk up the directory tree to find config.yaml."""
    current = Path(__file__).resolve()
    for parent in [current.parent, *current.parents]:
        if (parent / "config.yaml").exists():
            return parent
    raise FileNotFoundError("Could not find config.yaml in any parent directory.")

def load_config(path: str = None) -> dict:
    # If no path is given, automatically resolve to project root
    if path is None:
        filepath = _find_project_root() / "config.yaml"
    else:
        filepath = Path(path).resolve()

    p_str = str(filepath)
    if p_str not in _cache:
        with open(filepath, encoding="utf-8") as f:
            _cache[p_str] = yaml.safe_load(f)
    return _cache[p_str]

def get(section: str) -> dict:
    cfg = load_config()
    if section not in cfg:
        raise KeyError(f"Config section '{section}' not found. Available: {list(cfg.keys())}")
    return cfg[section]

def reset() -> None:
    """Useful for notebooks when you change config.yaml and want to reload it."""
    _cache.clear()