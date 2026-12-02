"""Tests for evaluating the agent during learning (``settings.evaluation``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from stable_baselines3.common.callbacks import ConvertCallback

from eta_ctrl import EtaCtrl
from examples.pendulum.main import get_path as get_pendulum_path
from examples.pendulum.pendulum import PendulumEnv

if TYPE_CHECKING:
    from pathlib import Path


class ShortEpisodePendulum(PendulumEnv):
    terminate_early = True

    def _step(self):
        reward, terminated, truncated, info = super()._step()
        if self.n_steps + 1 == 5:
            return reward, self.terminate_early, not self.terminate_early, info
        return reward, terminated, truncated, info


def create_experiment(
    tmp_path: Path,
    evaluation: dict[str, Any] | None,
    *,
    setup: dict[str, Any] | None = None,
    **settings_overrides: Any,
) -> EtaCtrl:
    """Create a small and fast learning experiment with the pendulum example."""
    settings: dict[str, Any] = {
        "episode_duration": 0.2,
        "n_episodes_learn": 2,
        "n_environments": 1,
        "log_to_file": False,
        "agent": {"n_steps": 4, "batch_size": 2, "n_epochs": 1, "policy_kwargs": {"net_arch": [8]}},
        "environment": {"do_render": False},
        **settings_overrides,
    }
    if evaluation is not None:
        settings["evaluation"] = evaluation

    return EtaCtrl(
        config_name="config_learning",
        root_path=get_pendulum_path(),
        config_relpath=".",
        config_overwrite={
            "paths": {"results_relpath": tmp_path / "results", "state_file_relpath": "pendulum_env_state_config.toml"},
            "setup": {
                "vectorizer_import": "stable_baselines3.common.vec_env.DummyVecEnv",
                "tensorboard_log": False,
                **(setup or {}),
            },
            "settings": settings,
        },
    )


def test_learn_with_evaluation(tmp_path: Path):
    create_experiment(tmp_path, {"eval_every_x_episodes": 1}).learn(series_name="series", run_name="run", reset=True)

    eval_path = tmp_path / "results" / "series" / "run_eval"
    assert (eval_path / "evaluations.npz").is_file()
    assert (eval_path / "best_model.zip").is_file()
    assert (eval_path / "vec_normalize.pkl").is_file()


@pytest.mark.parametrize("terminate_early", [True, False], ids=["terminated", "truncated"])
def test_evaluation_interval_counts_training_steps(tmp_path: Path, terminate_early: bool):
    experiment = create_experiment(
        tmp_path,
        {"eval_every_x_episodes": 2},
        setup={
            "environment_import": f"{__name__}.ShortEpisodePendulum",
            "vectorizer_import": "stable_baselines3.common.vec_env.SubprocVecEnv",
        },
        n_environments=2,
        episode_duration=0.5,
    )
    episode_end_steps = []

    def record_episode_ends(locals_: dict[str, Any], _globals: dict[str, Any]) -> bool:
        for done, info in zip(locals_["dones"], locals_["infos"], strict=True):
            if done:
                assert info["TimeLimit.truncated"] == (not terminate_early)
                episode_end_steps.append(locals_["self"].num_timesteps)
        return True

    with experiment.prepare_run(series_name="series", run_name="run", training=True) as run:
        run.environments.set_attr("terminate_early", terminate_early)
        run.learn(callbacks=ConvertCallback(record_episode_ends))
        assert episode_end_steps == [10, 10, 20, 20]
        with np.load(run.run_info.eval_path / "evaluations.npz") as evaluations:
            assert evaluations["timesteps"].tolist() == [20]


def test_learn_without_evaluation(tmp_path: Path):
    create_experiment(tmp_path, None).learn(series_name="series", run_name="run", reset=True)

    assert not (tmp_path / "results" / "series" / "run_eval").exists()


def test_eval_environment_uses_eval_scenario_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    experiment = create_experiment(tmp_path, {"eval_every_x_episodes": 1})
    eval_scenario_manager = object()
    monkeypatch.setattr(experiment.config.settings, "_eval_scenario_manager", eval_scenario_manager)
    captured: dict[str, Any] = {}
    monkeypatch.setattr("eta_ctrl.core.vectorize_environment", lambda **kwargs: captured.update(kwargs["env_settings"]))

    experiment._prepare_eval_environments(run_info=experiment._create_run_info("series", "run"))

    assert captured["scenario_manager"] is eval_scenario_manager
    assert "scenario_manager" not in experiment.config.settings.environment
