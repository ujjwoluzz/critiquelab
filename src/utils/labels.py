"""
Tone label constants and mappings. Single source of truth.
"""
from src.utils.config import load_config


def get_labels() -> list[str]:
    return load_config()["classifier"]["labels"]


def get_label2id() -> dict:
    return {l: i for i, l in enumerate(get_labels())}


def get_id2label() -> dict:
    return {i: l for i, l in enumerate(get_labels())}