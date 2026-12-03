"""Compatibility with previously recorded DIAL-MPC analyses."""

from experiments.dial_mpc.stability import main, replay, write_csv


if __name__ == "__main__":
    main(legacy=True)
