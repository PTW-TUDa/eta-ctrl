from __future__ import annotations

from logging import getLogger
from typing import TYPE_CHECKING

from stable_baselines3.common.callbacks import BaseCallback

if TYPE_CHECKING:
    from eta_ctrl.util.type_annotations import Path

log = getLogger(__name__)


class SaveVecNormalizeCallback(BaseCallback):
    """Save the normalization statistics of the training environments, if they are wrapped in ``VecNormalize``.

    Use this as ``callback_on_new_best`` of an ``EvalCallback``, so the statistics belonging to the best model are
    saved next to it. Without them, the best model cannot be used with normalized observations.

    :param save_path: File path to save the normalization statistics to.
    """

    def __init__(self, save_path: Path, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.save_path = save_path

    def __str__(self) -> str:
        """Human-readable string representation of SaveVecNormalizeCallback."""
        return f"{type(self).__name__}(saving to '{self.save_path}')"

    def __repr__(self) -> str:
        """Developer-friendly string representation of SaveVecNormalizeCallback."""
        return f"{type(self).__name__}(save_path='{self.save_path}', verbose={self.verbose})"

    def _on_step(self) -> bool:
        vec_normalize = self.model.get_vec_normalize_env()
        if vec_normalize is not None:
            log.debug(f"Saving normalization data of the best model to file: {self.save_path}.")
            vec_normalize.save(str(self.save_path))
        return True
