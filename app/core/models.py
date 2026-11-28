"""Device choice and shared (lazily loaded) deep-learning models."""
import threading

import torch

from ..config import DEVICE

_matchers = {}
_lock = threading.Lock()


def pick_device(name=None):
    name = name or DEVICE
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_info():
    dev = pick_device()
    info = {"device": dev.type, "torch": torch.__version__, "threads": torch.get_num_threads()}
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def get_matcher(features="superpoint", max_kpts=2048):
    """One Matcher per (feature type, keypoint budget), shared by all jobs (guarded by its own lock)."""
    from .matcher import Matcher
    key = (features, int(max_kpts))
    with _lock:
        if key not in _matchers:
            _matchers[key] = Matcher(features=features, max_kpts=max_kpts, device=pick_device())
        return _matchers[key]
