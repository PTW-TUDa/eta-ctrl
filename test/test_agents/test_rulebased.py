from unittest.mock import MagicMock

import gymnasium
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

from eta_ctrl.common import NoPolicy
from test.resources.agents.rule_based import RuleBasedController


class DictObsEnv(gymnasium.Env):
    """Environment with Dict observations and Box actions, as created by eta_ctrl environments."""

    def __init__(self, position: float = 0.5, empty: bool = False):
        super().__init__()
        self.position = position
        self.empty = empty
        if empty:
            self.observation_space = spaces.Dict({})
            self.action_space = spaces.Box(low=np.array([]), high=np.array([]), dtype=np.float32)
        else:
            self.observation_space = spaces.Dict(
                {"position": spaces.Box(-1, 1, shape=(1,), dtype=np.float32)},
            )
            self.action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.empty:
            return {}, {}
        return {"position": np.array([self.position], dtype=np.float32)}, {}

    def step(self, action):
        obs, info = self.reset()
        return obs, 0.0, False, False, info


class TestRuleBased:
    @pytest.fixture
    def vec_env(self):
        # 2 Environments
        env = DummyVecEnv([lambda: DictObsEnv(position=0.5), lambda: DictObsEnv(position=-0.5)])
        yield env
        env.close()

    @pytest.fixture
    def rb_agent(self, vec_env):
        return RuleBasedController(policy=NoPolicy, env=vec_env, actions_order=["force"], support_multi_env=True)

    def test_str(self, rb_agent):
        assert str(rb_agent) == "RuleBasedController(2 environment(s))"

    def test_repr(self, rb_agent, vec_env):
        expected = (
            f"RuleBasedController(num_envs=2, observation_space={vec_env.observation_space}, "
            f"action_space={vec_env.action_space})"
        )
        assert repr(rb_agent) == expected

    def test_predict(self, rb_agent, vec_env):
        actions, state = rb_agent.predict(vec_env.reset())

        assert state is None
        assert actions.shape == (2, 1)
        np.testing.assert_array_equal(actions, [[-1.0], [1.0]])

    def test_predict_missing_action(self, rb_agent, vec_env):
        rb_agent.control_rules = MagicMock(return_value={})
        with pytest.raises(ValueError, match="Missing: \\['force'\\]"):
            rb_agent.predict(vec_env.reset())

    def test_predict_empty_observations(self):
        """Test that the RuleBased agent handles empty observation and action spaces.

        This occurs in AutomaticMode when control logic is inside the FMU.
        control_rules IS called with empty observations for each environment (explicit over implicit).
        """
        vec_env = DummyVecEnv([lambda: DictObsEnv(empty=True)])
        try:
            agent = RuleBasedController(policy=NoPolicy, env=vec_env, actions_order=[])
            agent.control_rules = MagicMock(return_value={})

            actions, state = agent.predict({})

            assert isinstance(actions, np.ndarray)
            assert actions.shape == (1, 0)
            assert state is None
            agent.control_rules.assert_called_once_with({})
        finally:
            vec_env.close()
