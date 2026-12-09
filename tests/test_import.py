"""Smoke test: confirms the package is installed into the environment and importable."""

import craters


def test_package_imports():
    assert craters.__version__
