"""Compatibility entry point for saved analyses that import mpc.capture_margin."""

from .tests.capture_margin import main, replay, write_csv

__all__ = ["main", "replay", "write_csv"]

if __name__ == "__main__":
    main(legacy=True)
