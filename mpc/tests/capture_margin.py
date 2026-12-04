"""Replay capture margins for archived MPC implementation checks."""

from experiments.dial_mpc.stability import main, replay, write_csv


if __name__ == "__main__":
    main(legacy=True)
