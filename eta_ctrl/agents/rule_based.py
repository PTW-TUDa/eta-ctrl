from __future__ import annotations

import abc
from logging import getLogger
from typing import TYPE_CHECKING, cast

from gymnasium.vector.utils import create_empty_array, iterate

from eta_ctrl.agents.non_learning_agent import NonLearningAgent

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    import numpy as np
    from gymnasium import spaces
    from stable_baselines3.common.policies import BasePolicy
    from stable_baselines3.common.vec_env import VecEnv


log = getLogger(__name__)


class RuleBased(NonLearningAgent, abc.ABC):
    """The rule based agent base class provides the facilities to easily build a complete rule based agent. To achieve
    this, only the *control_rules* function must be implemented. It should take the observations of a single
    environment as input and provide the actions by name as an output.

    Like all non-learning agents, the rule based agent cannot learn, be saved or loaded
    (see :py:class:`~eta_ctrl.agents.non_learning_agent.NonLearningAgent`).
    Use EtaCtrl.play() to run experiments.

    :param policy: Agent policy. Parameter is not used in this agent and ignored.
    :param env: Environment to be controlled. Its observation space must be a Dict space.
    :param verbose: Logging verbosity.
    :param actions_order: Ordered names of the actions (usually the actions of the environment's StateConfig). They
        determine the order of the action array. Set automatically in the agent settings by the config.
    :param kwargs: Additional arguments as specified in stable_baselines3.common.base_class.
    """

    def __init__(
        self,
        policy: type[BasePolicy] | None,
        env: VecEnv,
        verbose: int = 1,
        *,
        actions_order: list[str],
        **kwargs: Any,
    ) -> None:
        super().__init__(policy=policy, env=env, verbose=verbose, actions_order=actions_order, **kwargs)

    @abc.abstractmethod
    def control_rules(self, observation: dict[str, np.ndarray]) -> Mapping[str, float | np.ndarray]:
        """This function is abstract and should be used to implement control rules which determine actions from
        the received observations.

        :param observation: Observations by name, as provided by a single, non vectorized environment.
        :return: Action values by name, as determined by the control rules. Must contain all actions
            of *actions_order*.
        """

    def predict(
        self,
        observation: np.ndarray | dict[str, np.ndarray],
        state: tuple[np.ndarray, ...] | None = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
        """Perform controller operations and return actions. It will take care of vectorization of environments.
        This will call the control_rules method which should implement the control rules for a single environment.

        :param observation: The observations of all (vectorized) environments.
        :param state: The last states (not used here).
        :param episode_start: The last masks (not used here).
        :param deterministic: Whether to return deterministic actions. This agent always returns
                              deterministic actions.
        :return: Tuple of the model's action and the next state (state is always None in this agent).
        """
        num_envs = self.get_env().num_envs
        action_array: np.ndarray = create_empty_array(self.action_space, n=num_envs)  # type: ignore[assignment]
        observation_space = cast("spaces.Dict", self.observation_space)

        # An empty observation space can occur when using AutomaticMode where control logic is inside the FMU.
        # gymnasium can't iterate over empty Dict spaces, so supply empty observations to control_rules instead.
        if observation_space.spaces:
            env_observations: list[dict[str, np.ndarray]] = list(iterate(observation_space, observation))
        else:
            log.debug("Empty observation space - supplying empty observations to control_rules")
            env_observations = [{} for _ in range(num_envs)]

        for idx, env_obs in enumerate(env_observations):
            actions = self.control_rules(env_obs)
            log.debug(f"Actions for environment {idx}: {actions}")
            action_array[idx] = self._actions_to_array(actions)

        return action_array, None
