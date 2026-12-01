from __future__ import annotations

from typing import TYPE_CHECKING

from eta_ctrl.agents import RuleBased

if TYPE_CHECKING:
    import numpy as np


class RuleBasedController(RuleBased):
    """A simple rule based agent for testing purposes. The agent works with environments that observe a "position"
    and control a "force"; the control rules push the position towards zero.
    """

    def control_rules(self, observation: dict[str, np.ndarray]) -> dict[str, float]:
        return {"force": 1.0 if observation["position"][0] < 0 else -1.0}
