"""Explicit isolated CPU verification (not a substitute for native ViT tests).

This runner bypasses only legacy package initialization and the real timm-backed
factory, which deliberately raises if used unmocked. All repository math,
clustering, train/eval paths, DummyViTEncoder and tests remain real. Run native
unittest discovery in a complete environment for final acceptance.
"""
import sys
import types
import unittest
from pathlib import Path

import torch


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "tests")]
    import models
    base = types.ModuleType("models.base")
    base.__path__ = [str(root / "models/base")]
    sys.modules["models.base"] = base
    models.base = base
    factory = types.ModuleType("models.model_My")

    def unavailable(*args, **kwargs):
        raise RuntimeError("Real timm ViT factory is unavailable in isolated verification.")

    factory.vit_base_patch16_224 = unavailable
    factory.vit_base_patch16_224_in21k = unavailable
    sys.modules["models.model_My"] = factory
    models.model_My = factory
    torch.set_num_threads(1)
    print("ISOLATED CPU TESTS: not native timm/ViT or CUDA acceptance", flush=True)
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_continual_vsmr*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
