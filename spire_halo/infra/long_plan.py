"""Frozen single-arm scale plans. Each manifest pins the raw training data, token cache and held-out split."""

import hashlib
import json

PINS = {
    "nested_180000": "0dc24d187c0b8ef00f1d464a31b4b6ca181020a96bdcc42f6b43cb35154e5852",
    "nested_595579": "1b05519289fdd27e004e2f3ce3c278a2a0bfc80516ab90c5cd4aec36588fd9eb",
}


# SHA-256 over little-endian uint32 row indices after stable within-update
# sorting of torch.randperm(rows, seed=42) on a single rank.
ORDER = {
    180000: "820b6afc240164fa73c785b250818f96ba3470948e754b81521b9de79d58957b",
    595579: "d0f3b0edb02d77ff211168a546832756c451d31fb8b6126531dc2a2476533af9",
}


# Separate canonical identity for a parsed plan, whose JSON key order can change.
_CANONICAL = {
    "nested_180000": "39ac38640937ce67078e2455817ffb89ec9e4e5b98f6f5c15b75fc6b72fdc7e8",
    "nested_595579": "78744f1ad592825b4a84aa9c783eac10198d1c720c579208caf5632c9275a9ba",
}


def check_manifest(name, spec):
    if hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() != _CANONICAL[name]:
        raise ValueError("Unregistered long training inputs")
