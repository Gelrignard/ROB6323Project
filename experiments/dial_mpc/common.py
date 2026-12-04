"""Defaults shared by the capture-point and maximum-wind evaluations."""

from mpc.trials import OUTPUTS, REPO, add_trial_arguments as add_controller_arguments
from mpc.trials import output_dir, run_trial, trial_settings

OUTPUT_ROOT = OUTPUTS / "experiments" / "dial_mpc"
DEFAULT_CONTROLLER = REPO / "mpc" / "tests" / "configs" / "g1_steering.json"

__all__ = ["DEFAULT_CONTROLLER", "OUTPUT_ROOT", "REPO", "add_trial_arguments", "output_dir", "run_trial", "trial_settings"]


def add_trial_arguments(parser):
    # Preserve the registered evaluation protocol when no controller is specified.
    add_controller_arguments(parser, default_controller=DEFAULT_CONTROLLER)
