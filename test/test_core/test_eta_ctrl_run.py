"""Unit tests for :class:`~eta_ctrl.core.EtaCtrlRun` using a mock agent and scripted fake environments."""

import json
from unittest.mock import MagicMock, Mock, call

import numpy as np
import pytest
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

import eta_ctrl.core as core_module


class _DummyCallback(BaseCallback):
    def _on_step(self) -> bool:
        return True


@pytest.fixture
def patch_logging(monkeypatch):
    """Replace the file-writing log helpers used by learn() and play()."""
    monkeypatch.setattr(core_module, "log_net_arch", MagicMock())
    monkeypatch.setattr(core_module, "log_run_config", MagicMock())


def test_str_and_repr(make_run, mock_agent):
    run = make_run()
    agent_name = type(mock_agent).__name__

    assert str(run) == f"EtaCtrlRun(series='series', name='run', {agent_name} on 1 environment(s))"
    assert repr(run) == (
        f"EtaCtrlRun(series='series', name='run', agent={agent_name}, n_envs=1, normalized=False, eval_n_envs=None)"
    )


def test_str_and_repr_normalized_with_evaluation(make_run, mock_agent, fake_vec_env):
    run = make_run(
        environments=fake_vec_env(n_envs=4, spec=VecNormalize),
        eval_environments=fake_vec_env(n_envs=2),
    )
    agent_name = type(mock_agent).__name__

    assert str(run) == f"EtaCtrlRun(series='series', name='run', {agent_name} on 4 environment(s))"
    assert repr(run) == (
        f"EtaCtrlRun(series='series', name='run', agent={agent_name}, n_envs=4, normalized=True, eval_n_envs=2)"
    )


def test_learn_writes_run_info_file(make_run, run_info):
    """Runs the real log helpers, unlike the tests in :class:`TestLearn` (which use ``patch_logging``)."""
    make_run().learn()

    content = json.loads(run_info.run_info_path.read_text())
    assert content["name"] == run_info.name
    assert content["series"] == run_info.series


@pytest.mark.usefixtures("patch_logging")
class TestLearn:
    def test_learn_arguments(self, make_run, mock_agent, config, run_info):
        make_run().learn()

        mock_agent.learn.assert_called_once()
        kwargs = mock_agent.learn.call_args.kwargs
        assert kwargs["total_timesteps"] == config.settings.n_learn_timesteps
        assert kwargs["tb_log_name"] == run_info.name

    def test_checkpoint_callback(self, make_run, mock_agent, config, run_info):
        make_run().learn()

        callback = mock_agent.learn.call_args.kwargs["callback"]
        assert isinstance(callback, CallbackList)
        assert len(callback.callbacks) == 1
        checkpoint = callback.callbacks[0]
        assert isinstance(checkpoint, CheckpointCallback)
        assert checkpoint.save_freq == config.settings.checkpoint_save_freq
        assert checkpoint.save_path == str(run_info.models_path)
        assert checkpoint.name_prefix == run_info.name

    def test_user_callbacks_are_appended(self, make_run, mock_agent):
        user_callback = _DummyCallback()
        make_run().learn(callbacks=user_callback)

        callbacks = mock_agent.learn.call_args.kwargs["callback"].callbacks
        assert isinstance(callbacks[0], CheckpointCallback)
        assert callbacks[1:] == [user_callback]

    def test_call_order(self, make_run, mock_agent, fake_vec_env, config, run_info):
        envs = fake_vec_env()
        manager = Mock()
        manager.attach_mock(envs, "envs")
        manager.attach_mock(mock_agent, "agent")

        make_run(environments=envs).learn()

        relevant = [c for c in manager.mock_calls if c[0] in {"envs.seed", "agent.learn", "envs.reset", "agent.save"}]
        assert [c[0] for c in relevant] == ["envs.seed", "agent.learn", "envs.reset", "agent.save"]
        assert relevant[0] == call.envs.seed(config.settings.seed)
        assert relevant[3] == call.agent.save(run_info.run_model_path)

    @pytest.mark.parametrize("spec", [VecEnv, VecNormalize])
    def test_normalization_data_is_saved_only_for_vec_normalize(self, make_run, fake_vec_env, run_info, spec):
        envs = fake_vec_env(spec=spec)
        make_run(environments=envs).learn()

        if spec is VecNormalize:
            envs.save.assert_called_once_with(str(run_info.vec_normalize_path))
        else:
            assert not any(c[0] == "save" for c in envs.mock_calls)

    def test_os_error_saves_model_before_error(self, make_run, mock_agent, config, run_info):
        mock_agent.learn.side_effect = OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            make_run().learn()

        expected = run_info.series_results_path / f"{run_info.name}_{config.paths.model_before_error_filename}"
        mock_agent.save.assert_called_once_with(str(expected))

    def test_reset_error_after_learning_is_wrapped(self, make_run, mock_agent, fake_vec_env):
        envs = fake_vec_env()
        envs.reset.side_effect = ValueError("bad reset")

        with pytest.raises(ValueError, match="error occurred when the environment is resetting") as exc_info:
            make_run(environments=envs).learn()

        assert isinstance(exc_info.value.__cause__, ValueError)
        mock_agent.save.assert_not_called()


@pytest.mark.usefixtures("patch_logging")
class TestPlay:
    def test_stops_after_n_episodes(self, make_run, fake_vec_env, config):
        assert config.settings.n_episodes_play == 2
        envs = fake_vec_env([[False], [False], [True], [False], [False], [True], [False]])

        make_run(environments=envs).play()

        assert envs.step.call_count == 6

    def test_episodes_are_counted_over_all_environments(self, make_run, fake_vec_env):
        envs = fake_vec_env([[False, False], [True, True], [False, False]], n_envs=2)

        make_run(environments=envs).play()

        assert envs.step.call_count == 2

    def test_seeds_and_resets_once_at_start(self, make_run, fake_vec_env, config):
        envs = fake_vec_env([[False], [True], [True]])

        make_run(environments=envs).play()

        envs.seed.assert_called_once_with(config.settings.seed)
        envs.reset.assert_called_once_with()

    def test_predict_receives_latest_observations(self, make_run, mock_agent, fake_vec_env):
        envs = fake_vec_env([[False], [True], [True]])

        make_run(environments=envs).play()

        observations = [c.kwargs["observation"] for c in mock_agent.predict.call_args_list]
        np.testing.assert_array_equal(observations, [[[0.0]], [[1.0]], [[2.0]]])
        assert all(c.kwargs["deterministic"] is True for c in mock_agent.predict.call_args_list)

    @pytest.mark.parametrize(
        ("round_actions", "scale_actions", "predicted", "expected"),
        [
            (None, None, [[0.123456]], [[0.123456]]),
            (None, 2.0, [[0.123456]], [[0.246912]]),
            (2, 3.0, [[0.123456]], [[0.37]]),
        ],
    )
    def test_action_transformation(
        self, core_config, make_run, mock_agent, fake_vec_env, round_actions, scale_actions, predicted, expected
    ):
        config = core_config(
            {"settings": {"round_actions": round_actions, "scale_actions": scale_actions, "n_episodes_play": 1}}
        )
        mock_agent.predict.return_value = (np.array(predicted), None)
        envs = fake_vec_env([[True]])

        make_run(config=config, environments=envs).play()

        np.testing.assert_allclose(envs.step.call_args.args[0], expected)

    def test_initial_reset_error_propagates(self, make_run, fake_vec_env):
        envs = fake_vec_env()
        envs.reset.side_effect = RuntimeError("reset failed")

        with pytest.raises(RuntimeError, match="reset failed"):
            make_run(environments=envs).play()

        envs.step.assert_not_called()

    def test_step_error_resets_and_reraises(self, make_run, fake_vec_env):
        envs = fake_vec_env()
        envs.step.side_effect = RuntimeError("step failed")

        with pytest.raises(RuntimeError, match="step failed"):
            make_run(environments=envs).play()

        assert envs.reset.call_count == 2

    def test_step_and_reset_error_raises_step_error(self, make_run, fake_vec_env):
        envs = fake_vec_env()
        envs.step.side_effect = RuntimeError("step failed")
        reset_error = OSError("reset failed")
        envs.reset.side_effect = [np.zeros((1, 1)), reset_error]

        with pytest.raises(RuntimeError, match="step failed") as exc_info:
            make_run(environments=envs).play()

        assert exc_info.value.__cause__ is reset_error

    def test_keyboard_interrupt_resets_environments(self, make_run, fake_vec_env):
        envs = fake_vec_env()
        envs.step.side_effect = KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            make_run(environments=envs).play()

        assert envs.reset.call_count == 2
