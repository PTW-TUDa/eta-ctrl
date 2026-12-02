from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from eta_ctrl import get_logger
from eta_ctrl.core import EtaCtrl

if TYPE_CHECKING:
    from typing import Any


def main() -> None:
    get_logger()
    root_path = get_path()

    conventional(root_path)
    machine_learning(root_path)


def conventional(root_path: pathlib.Path, overwrite: dict[str, Any] | None = None) -> None:
    """Perform a conventionally controlled experiment with the pendulum environment.
    This uses the pendulum_conventional config file.

    :param root_path: Root path of the experiment.
    :param overwrite: Additional config values to overwrite values from JSON.
    """
    experiment = EtaCtrl(
        config_name="config_conventional", root_path=root_path, config_overwrite=overwrite, config_relpath="."
    )
    experiment.play(series_name="conventional_series", run_name="run1")


def machine_learning(root_path: pathlib.Path, overwrite: dict[str, Any] | None = None) -> None:
    """Perform machine learning experiment with the pendulum environment.
    This uses the pendulum_learning config file.

    :param root_path: Root path of the experiment.
    :param overwrite: Additional config values to overwrite values from JSON.
    """
    # --main--

    experiment = EtaCtrl(
        config_name="config_learning", root_path=root_path, config_overwrite=overwrite, config_relpath="."
    )
    experiment.learn(series_name="learning_series", run_name="run1", reset=True)
    experiment.play(series_name="learning_series", run_name="run1")
    # --main--


def machine_learning_evaluation(root_path: pathlib.Path, overwrite: dict[str, Any] | None = None) -> None:
    """Perform machine learning experiment with the pendulum environment and evaluate the agent during learning.
    This uses the config_learning_evaluation config file.

    :param root_path: Root path of the experiment.
    :param overwrite: Additional config values to overwrite values from JSON.
    """
    experiment = EtaCtrl(
        config_name="config_learning_evaluation", root_path=root_path, config_overwrite=overwrite, config_relpath="."
    )
    experiment.learn(series_name="learning_evaluation_series", run_name="run1", reset=True)


def get_path() -> pathlib.Path:
    """Get the path of this file.

    :return: Path to this file.
    """
    return pathlib.Path(__file__).parent


if __name__ == "__main__":
    import sys

    sys.path.append(pathlib.Path(__file__).parent.parent.parent.as_posix())

    main()
