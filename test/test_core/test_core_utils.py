"""Tests for the helpers in :mod:`eta_ctrl.core_utils`.

See test/test_util.py for tests of the underlying :func:`~eta_ctrl.util.io_utils.backup_file` helper.
"""

from unittest.mock import MagicMock

import pytest
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

from eta_ctrl.core_utils import _check_tensorboard_log, initialize_agent, load_agent, vectorize_environment
from test.test_envs.base_test_classes import TestBaseEnv


def obs_mean(envs: VecNormalize) -> float:
    """Return one scalar observation running mean, regardless of whether the obs space is a Box or a Dict."""
    obs_rms = envs.obs_rms
    if isinstance(obs_rms, dict):
        obs_rms = next(iter(obs_rms.values()))
    assert isinstance(obs_rms, RunningMeanStd)
    return obs_rms.mean[0]


def set_obs_mean(envs: VecNormalize, value: float) -> None:
    """Set every observation running mean to ``value``, for a Box or a Dict obs space."""
    obs_rms = envs.obs_rms
    rms_list = obs_rms.values() if isinstance(obs_rms, dict) else [obs_rms]
    for rms in rms_list:
        rms.mean[:] = value


@pytest.fixture
def env_settings(state_config_factory):
    return {
        "state_config": state_config_factory("default"),
        "episode_duration": 7200,
        "sampling_time": 300,
    }


@pytest.fixture
def vectorize(run_info, env_settings):
    """Call vectorize_environment() with TestBaseEnv and default arguments; created environments are closed."""
    created = []

    def _vectorize(**kwargs):
        defaults = {"env": TestBaseEnv, "run_info": run_info, "env_settings": env_settings, "callback": MagicMock()}
        created.append(vectorize_environment(**(defaults | kwargs)))
        return created[-1]

    yield _vectorize
    for envs in created:
        envs.close()


class TestVectorizeEnvironment:
    def test_environment_arguments(self, vectorize, run_info):
        callback = MagicMock()
        envs = vectorize(callback=callback, verbose=1)

        assert isinstance(envs, DummyVecEnv)
        env = envs.envs[0]
        assert env.env_id == 1
        assert env.run_info is run_info
        assert env.callback is callback
        assert env.verbose == 1

    def test_verbose_from_env_settings_takes_precedence(self, vectorize, env_settings):
        env_settings["verbose"] = 1

        assert vectorize(verbose=3).envs[0].verbose == 1

    def test_env_settings_are_not_mutated(self, vectorize, env_settings):
        env_settings["verbose"] = 1
        before = dict(env_settings)

        vectorize()

        assert env_settings == before

    def test_dummy_vec_env_is_limited_to_one_environment(self, vectorize, caplog):
        envs = vectorize(vectorizer=DummyVecEnv, n=2)

        assert envs.num_envs == 1
        assert "Setting number of environments to 1" in caplog.text

    def test_monitor_wrapper(self, vectorize):
        assert isinstance(vectorize(monitor_wrapper=True), VecMonitor)

    @pytest.mark.parametrize(("norm_obs", "norm_reward"), [(True, False), (False, True), (True, True)])
    def test_new_normalization_wrapper(self, vectorize, norm_obs, norm_reward):
        envs = vectorize(training=False, norm_wrapper_obs=norm_obs, norm_wrapper_reward=norm_reward)

        assert isinstance(envs, VecNormalize)
        assert (envs.training, envs.norm_obs, envs.norm_reward) == (False, norm_obs, norm_reward)

    def test_loaded_normalization_wrapper_uses_current_flags(self, vectorize, run_info):
        envs = vectorize(training=True, norm_wrapper_obs=True)
        set_obs_mean(envs, 42.0)
        envs.save(str(run_info.vec_normalize_path))

        loaded = vectorize(training=False, norm_wrapper_obs=False, norm_wrapper_reward=True)

        assert obs_mean(loaded) == pytest.approx(42.0)
        assert (loaded.training, loaded.norm_obs, loaded.norm_reward) == (False, False, True)
        assert run_info.vec_normalize_path.is_file()


class TestVectorizeEnvironmentReset:
    """Tests that vectorize_environment() respects the reset flag for normalization data."""

    def _vectorize(self, vectorize, *, reset=False) -> VecNormalize:
        envs = vectorize(training=True, reset=reset, norm_wrapper_obs=True)
        assert isinstance(envs, VecNormalize)
        return envs

    def test_reset_true_backs_up_and_creates_fresh_normalization(self, vectorize, run_info):
        envs = self._vectorize(vectorize)
        set_obs_mean(envs, 42.0)
        envs.save(str(run_info.vec_normalize_path))

        fresh = self._vectorize(vectorize, reset=True)

        assert obs_mean(fresh) == pytest.approx(0.0)
        assert not run_info.vec_normalize_path.is_file()
        path = run_info.vec_normalize_path
        assert len(list(path.parent.glob(f"{path.stem}_*.bak{path.suffix}"))) == 1

    def test_reset_true_without_existing_data_creates_fresh_wrapper(self, vectorize, run_info):
        assert not run_info.vec_normalize_path.is_file()

        fresh = self._vectorize(vectorize, reset=True)

        assert obs_mean(fresh) == pytest.approx(0.0)


class TestCheckTensorboardLog:
    def test_disabled(self):
        assert _check_tensorboard_log(False, None) == {}

    def test_enabled_without_path_raises(self):
        with pytest.raises(ValueError, match="path for results must be specified"):
            _check_tensorboard_log(True, None)

    def test_enabled_with_path(self, tmp_path):
        assert _check_tensorboard_log(True, tmp_path) == {"tensorboard_log": str(tmp_path)}


class _AlgoWithSeed:
    def __init__(self, policy, env, seed=None, learning_rate=0.1):
        self.kwargs = {"policy": policy, "env": env, "seed": seed, "learning_rate": learning_rate}


class _AlgoWithoutSeed:
    def __init__(self, policy, env, learning_rate=0.1):
        self.kwargs = {"policy": policy, "env": env, "learning_rate": learning_rate}


class _AlgoWithKwargs:
    def __init__(self, policy, env, **kwargs):
        self.kwargs = {"policy": policy, "env": env, **kwargs}


class TestInitializeAgent:
    def test_seed_is_passed(self):
        agent = initialize_agent(_AlgoWithSeed, "policy", "envs", {"learning_rate": 0.5}, seed=7)

        assert agent.kwargs == {"policy": "policy", "env": "envs", "seed": 7, "learning_rate": 0.5}

    def test_seed_from_settings_takes_precedence(self):
        agent = initialize_agent(_AlgoWithSeed, "policy", "envs", {"seed": 3}, seed=7)

        assert agent.kwargs["seed"] == 3

    def test_seed_is_dropped_if_not_accepted(self, caplog):
        agent = initialize_agent(_AlgoWithoutSeed, "policy", "envs", {}, seed=7)

        assert "seed" not in agent.kwargs
        assert "'seed' is not a valid parameter" in caplog.text

    def test_seed_is_passed_as_kwarg(self):
        agent = initialize_agent(_AlgoWithKwargs, "policy", "envs", {}, seed=7)

        assert agent.kwargs["seed"] == 7

    def test_tensorboard_log_is_passed(self, tmp_path):
        agent = initialize_agent(_AlgoWithKwargs, "policy", "envs", {}, tensorboard_log=True, log_path=tmp_path)

        assert agent.kwargs["tensorboard_log"] == str(tmp_path)

    @pytest.mark.parametrize("algo", [_AlgoWithSeed, _AlgoWithoutSeed, _AlgoWithKwargs])
    def test_algo_settings_are_not_mutated(self, algo):
        algo_settings = {"learning_rate": 0.5}

        initialize_agent(algo, "policy", "envs", algo_settings, seed=7)

        assert algo_settings == {"learning_rate": 0.5}


class TestLoadAgent:
    def test_missing_model_raises(self, tmp_path):
        with pytest.raises(OSError, match="Path not found"):
            load_agent(MagicMock(), "envs", {}, tmp_path / "missing.zip")

    def test_agent_is_loaded_from_existing_model(self, tmp_path):
        model_path = tmp_path / "model.zip"
        model_path.write_bytes(b"model")
        algo = MagicMock()

        agent = load_agent(algo, "envs", {"learning_rate": 0.5}, model_path, tensorboard_log=True, log_path=tmp_path)

        assert agent is algo.load.return_value
        algo.load.assert_called_once_with(model_path, "envs", learning_rate=0.5, tensorboard_log=str(tmp_path))

    def test_os_error_while_loading_is_reraised(self, tmp_path):
        model_path = tmp_path / "model.zip"
        model_path.write_bytes(b"model")
        algo = MagicMock()
        algo.load.side_effect = OSError(2, "No such file", "inner.pkl")

        with pytest.raises(OSError, match=r"Model couldn't be loaded: No such file. Filename: inner.pkl"):
            load_agent(algo, "envs", {}, model_path)
