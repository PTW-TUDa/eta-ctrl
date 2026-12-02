"""Minimal, deterministic environment and agent for testing :class:`~eta_ctrl.core.EtaCtrl` and
:class:`~eta_ctrl.core.EtaCtrlRun` with a real configuration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from eta_ctrl.agents import RuleBased
from eta_ctrl.envs import BaseEnv

if TYPE_CHECKING:
    from typing import Any

    from stable_baselines3.common.policies import BasePolicy
    from stable_baselines3.common.vec_env import VecEnv


class CoreTestEnv(BaseEnv):
    """Integrator environment: the observation ``x`` accumulates the action ``u`` in every step.

    The reward is ``-abs(x)`` and episodes end by time limit only (see :meth:`BaseEnv._truncated`).
    """

    version = "v0.1"
    description = "Deterministic integrator environment for core tests"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        #: Number of times close() was called.
        self.n_closed: int = 0

    def _step(self) -> tuple[float, bool, bool, dict]:
        x = self.state_log[-1]["x"] + self.state["u"]
        self.state["x"] = x
        return -float(np.abs(x[0])), False, False, {}

    def _reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> dict[str, Any]:
        self.state["x"] = np.array([0.0])
        return {}

    def render(self) -> None:
        pass

    def close(self) -> None:
        self.n_closed += 1


class ConstantAgent(RuleBased):
    """Rule based agent which always returns the same action.

    :param policy: Agent policy (not used, NoPolicy).
    :param env: Environment to be controlled.
    :param verbose: Logging verbosity.
    :param action_value: Value of the constant action.
    :param kwargs: Additional arguments as specified in stable_baselines3.common.base_class.
    """

    def __init__(
        self,
        policy: type[BasePolicy],
        env: VecEnv,
        verbose: int = 1,
        action_value: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(policy=policy, env=env, verbose=verbose, **kwargs)
        self.action_value = action_value

    def control_rules(self, observation: np.ndarray | dict[str, np.ndarray]) -> np.ndarray:
        return np.array([self.action_value], dtype=np.float32)
