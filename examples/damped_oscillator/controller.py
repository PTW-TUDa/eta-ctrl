from __future__ import annotations

from typing import TYPE_CHECKING

from eta_ctrl.agents import RuleBased

if TYPE_CHECKING:
    from typing import Any

    import numpy as np
    from stable_baselines3.common.base_class import BasePolicy
    from stable_baselines3.common.vec_env import VecEnv


class DampedOscillatorControl(RuleBased):
    """
    Simple controller for input signal of damped oscillator model.

    :param policy: Agent policy. Parameter is not used in this agent and can be set to NoPolicy.
    :param env: Environment to be controlled.
    :param verbose: Logging verbosity.
    :param actions_order: Ordered names of the actions. Set automatically by the config.
    :param p: Proportional factor for the PID controller
    :param i: Integral factor for the PID controller
    :param d: Derivative factor for the PID controller
    :param kwargs: Additional arguments as specified in stable_baselines3.common.base_class.
    """

    def __init__(
        self,
        policy: type[BasePolicy],
        env: VecEnv,
        verbose: int = 1,
        *,
        actions_order: list[str],
        p: float,
        i: float,
        d: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(policy=policy, env=env, verbose=verbose, actions_order=actions_order, **kwargs)

        #: Proportional factor for the PID controller.
        self.p = p
        #: Integral factor for the PID controller.
        self.i = i
        #: Derivative factor for the PID controller.
        self.d = d
        #: Integral error value.
        self.integral = 0

    def control_rules(self, observation: dict[str, np.ndarray]) -> dict[str, float]:
        """
        Controller of the model. This implements a simple PID controller

        :param observation: Observation from the environment.
        :returns: Resulting action by name from the PID controller.
        """
        s = observation["s"][0]
        v = observation["v"][0]
        a = observation["a"][0]  # noqa: F841
        self.integral += s

        u = -(self.p * s + self.i * self.integral + self.d * v)

        return {"u": u}
