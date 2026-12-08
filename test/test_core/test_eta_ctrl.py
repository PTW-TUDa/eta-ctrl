"""Tests for :class:`~eta_ctrl.core.EtaCtrl` with the real (minimal) configuration from ``test/resources/core``."""

from unittest.mock import MagicMock

import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import eta_ctrl.core as core_module
from eta_ctrl.common import CallbackEnvironment, NoPolicy
from eta_ctrl.core import EtaCtrl, EtaCtrlRun
from test.resources.core.core_test_env import ConstantAgent, CoreTestEnv
from test.test_core.conftest import CONFIG_NAME

PPO_OVERWRITE = {
    "setup": {
        "agent_import": "stable_baselines3.PPO",
        "policy_import": "stable_baselines3.common.policies.MultiInputActorCriticPolicy",
    },
    "settings": {
        "agent": {"n_steps": 4, "batch_size": 2, "n_epochs": 1, "policy_kwargs": {"net_arch": [8]}},
    },
}


@pytest.fixture
def make_ctrl(core_resources_path, config_overwrite):
    """Factory for an EtaCtrl instance using the core test config: ``make_ctrl(overwrite=None) -> EtaCtrl``."""

    def _make_ctrl(overwrite=None):
        return EtaCtrl(
            CONFIG_NAME,
            root_path=core_resources_path,
            config_overwrite=config_overwrite(overwrite),
            config_relpath=".",
        )

    return _make_ctrl


@pytest.fixture
def ctrl(make_ctrl):
    return make_ctrl()


@pytest.fixture
def created_envs(monkeypatch):
    """Record all vectorized environments created by EtaCtrl (they are closed and unreachable afterwards)."""
    created = []
    vectorize = core_module.vectorize_environment

    def _vectorize(**kwargs):
        created.append(vectorize(**kwargs))
        return created[-1]

    monkeypatch.setattr(core_module, "vectorize_environment", _vectorize)
    return created


def backups_of(path):
    return list(path.parent.glob(f"{path.stem}_*.bak{path.suffix}"))


def run_info_of(ctrl, series="s", name="r"):
    """Return the run info (paths) of a run which was executed by ``ctrl``."""
    return ctrl._create_run_info(series, name)


class TestConstruction:
    def test_config_is_loaded(self, ctrl, core_resources_path):
        assert ctrl.config.root_path == core_resources_path
        assert ctrl.config.setup.environment_class is CoreTestEnv
        assert ctrl.config.setup.agent_class is ConstantAgent

    def test_str_and_repr(self, ctrl, core_resources_path):
        assert str(ctrl) == f"EtaCtrl(config='{CONFIG_NAME}', env=CoreTestEnv, agent=ConstantAgent)"
        assert repr(ctrl) == (
            f"EtaCtrl(config_name='{CONFIG_NAME}', root_path='{core_resources_path}', n_envs=1, evaluation=False)"
        )

    def test_repr_with_evaluation(self, make_ctrl, core_resources_path):
        ctrl = make_ctrl({"settings": {"n_environments": 2, "evaluation": {}}})

        assert repr(ctrl) == (
            f"EtaCtrl(config_name='{CONFIG_NAME}', root_path='{core_resources_path}', n_envs=2, evaluation=True)"
        )


class TestPrepareRun:
    def test_yields_prepared_run(self, ctrl):
        with ctrl.prepare_run(series_name="series", run_name="run", run_description="description") as run:
            assert isinstance(run, EtaCtrlRun)
            assert run.config is ctrl.config
            assert (run.run_info.series, run.run_info.name, run.run_info.description) == (
                "series",
                "run",
                "description",
            )
            assert run.run_info.series_results_path.is_dir()
            assert run.run_info.models_path.is_dir()
            assert (run.run_info.env_version, run.run_info.env_description) == CoreTestEnv.get_info()
            assert isinstance(run.environments, DummyVecEnv)
            assert run.environments.num_envs == 1
            assert isinstance(run.agent, ConstantAgent)

    def test_missing_names_default_to_empty_strings(self, ctrl):
        with ctrl.prepare_run() as run:
            assert (run.run_info.series, run.run_info.name) == ("", "")
            assert run.run_info.series_results_path == run.run_info.results_path

    def test_environments_are_closed_on_exit(self, ctrl):
        with ctrl.prepare_run(series_name="series", run_name="run") as run:
            env = run.environments.envs[0]
            assert env.n_closed == 0

        assert env.n_closed == 1

    def test_environments_are_closed_on_error_in_context(self, ctrl):
        with pytest.raises(RuntimeError, match="inside"), ctrl.prepare_run(series_name="s", run_name="r") as run:  # noqa: PT012
            env = run.environments.envs[0]
            raise RuntimeError("inside")  # noqa: EM101

        assert env.n_closed == 1

    def test_environments_are_closed_when_agent_creation_fails(self, ctrl, created_envs, monkeypatch):
        monkeypatch.setattr(EtaCtrl, "prepare_agent", MagicMock(side_effect=RuntimeError("no agent")))

        with pytest.raises(RuntimeError, match="no agent"), ctrl.prepare_run(series_name="s", run_name="r"):
            pass

        assert created_envs[0].envs[0].n_closed == 1

    def test_environment_creation_failure(self, ctrl, monkeypatch, caplog):
        monkeypatch.setattr(EtaCtrl, "_prepare_environments", MagicMock(side_effect=RuntimeError("no envs")))
        prepare_agent = MagicMock()
        monkeypatch.setattr(EtaCtrl, "prepare_agent", prepare_agent)

        with pytest.raises(RuntimeError, match="no envs"), ctrl.prepare_run(series_name="s", run_name="r"):
            pass

        prepare_agent.assert_not_called()
        assert "Environment initialization failed." in caplog.text

    @pytest.mark.parametrize(("training", "reset"), [(True, True), (False, False)])
    def test_environment_settings_are_forwarded(self, make_ctrl, monkeypatch, training, reset):
        ctrl = make_ctrl(
            {"setup": {"monitor_wrapper": True, "norm_wrapper_obs": True}, "settings": {"plot_interval": 3}}
        )
        vectorize = MagicMock(wraps=core_module.vectorize_environment)
        monkeypatch.setattr(core_module, "vectorize_environment", vectorize)

        with ctrl.prepare_run(series_name="s", run_name="r", training=training, reset=reset) as run:
            kwargs = vectorize.call_args.kwargs
            assert kwargs["env"] is CoreTestEnv
            assert kwargs["run_info"] is run.run_info
            assert kwargs["env_settings"] == ctrl.config.settings.environment
            assert kwargs["vectorizer"] is ctrl.config.setup.vectorizer_class
            assert kwargs["n"] == ctrl.config.settings.n_environments
            assert kwargs["seed"] == ctrl.config.settings.seed
            assert kwargs["verbose"] == ctrl.config.settings.verbose
            assert (kwargs["training"], kwargs["reset"]) == (training, reset)
            assert (kwargs["monitor_wrapper"], kwargs["norm_wrapper_obs"], kwargs["norm_wrapper_reward"]) == (
                True,
                True,
                False,
            )
            assert isinstance(kwargs["callback"], CallbackEnvironment)
            assert kwargs["callback"].plot_interval == 3

    def test_log_to_file(self, make_ctrl):
        ctrl = make_ctrl({"settings": {"log_to_file": True}})

        with ctrl.prepare_run(series_name="s", run_name="r") as run:
            assert run.run_info.log_output_path.is_file()

    @pytest.mark.parametrize("reset", [True, False])
    def test_reset_is_forwarded_to_agent(self, ctrl, monkeypatch, reset):
        prepare_agent = MagicMock(wraps=ctrl.prepare_agent)
        monkeypatch.setattr(ctrl, "prepare_agent", prepare_agent)

        with ctrl.prepare_run(series_name="s", run_name="r", reset=reset) as run:
            prepare_agent.assert_called_once_with(environments=run.environments, run_info=run.run_info, reset=reset)

    def test_config_is_not_mutated(self, make_ctrl, created_envs):
        ctrl = make_ctrl({"settings": {"environment": {"verbose": 1}}})
        environment_before = dict(ctrl.config.settings.environment)
        agent_before = dict(ctrl.config.settings.agent)

        for _ in range(2):
            with ctrl.prepare_run(series_name="s", run_name="r"):
                pass

        assert ctrl.config.settings.environment == environment_before
        assert ctrl.config.settings.agent == agent_before
        assert [envs.envs[0].verbose for envs in created_envs] == [1, 1]


class TestPrepareAgent:
    @pytest.fixture
    def run_info(self, ctrl):
        return ctrl._create_run_info("series", "run")

    @pytest.fixture
    def agent_functions(self, monkeypatch):
        initialize_agent, load_agent = MagicMock(name="initialize_agent"), MagicMock(name="load_agent")
        monkeypatch.setattr(core_module, "initialize_agent", initialize_agent)
        monkeypatch.setattr(core_module, "load_agent", load_agent)
        return initialize_agent, load_agent

    def test_initializes_new_agent(self, ctrl, run_info, agent_functions):
        initialize_agent, load_agent = agent_functions
        envs = MagicMock()

        agent = ctrl.prepare_agent(environments=envs, run_info=run_info)

        assert agent is initialize_agent.return_value
        initialize_agent.assert_called_once_with(
            ConstantAgent,
            NoPolicy,
            envs,
            ctrl.config.settings.agent,
            ctrl.config.settings.seed,
            tensorboard_log=False,
            log_path=run_info.series_results_path,
        )
        load_agent.assert_not_called()

    def test_loads_agent_from_existing_model(self, ctrl, run_info, agent_functions):
        initialize_agent, load_agent = agent_functions
        run_info.run_model_path.write_bytes(b"old-model")
        envs = MagicMock()

        agent = ctrl.prepare_agent(environments=envs, run_info=run_info)

        assert agent is load_agent.return_value
        load_agent.assert_called_once_with(
            ConstantAgent,
            envs,
            ctrl.config.settings.agent,
            run_info.run_model_path,
            tensorboard_log=False,
            log_path=run_info.series_results_path,
        )
        initialize_agent.assert_not_called()

    def test_reset_backs_up_existing_model(self, ctrl, run_info, agent_functions):
        initialize_agent, load_agent = agent_functions
        model_path = run_info.run_model_path
        model_path.write_bytes(b"old-model")

        ctrl.prepare_agent(environments=MagicMock(), run_info=run_info, reset=True)

        initialize_agent.assert_called_once()
        load_agent.assert_not_called()
        assert not model_path.exists()
        backups = backups_of(model_path)
        assert len(backups) == 1
        assert backups[0].read_bytes() == b"old-model"


class TestLearnAndPlayDelegation:
    @pytest.fixture
    def prepare_run(self, monkeypatch):
        prepare_run = MagicMock()
        monkeypatch.setattr(EtaCtrl, "prepare_run", prepare_run)
        return prepare_run

    def test_learn(self, make_ctrl, prepare_run):
        ctrl = make_ctrl(PPO_OVERWRITE)
        callback = object()

        ctrl.learn(series_name="s", run_name="r", run_description="d", reset=True, callbacks=callback)

        prepare_run.assert_called_once_with(
            series_name="s", run_name="r", run_description="d", reset=True, training=True
        )
        prepare_run.return_value.__enter__.return_value.learn.assert_called_once_with(callbacks=callback)

    def test_play(self, ctrl, prepare_run):
        ctrl.play(series_name="s", run_name="r", run_description="d")

        prepare_run.assert_called_once_with(
            series_name="s", run_name="r", run_description="d", reset=False, training=False
        )
        prepare_run.return_value.__enter__.return_value.play.assert_called_once_with()

    def test_learn_skips_non_learning_agents(self, make_ctrl, monkeypatch, caplog):
        # The check happens before any environment or agent is built, so the MPC agent needs no extra resources.
        ctrl = make_ctrl({"setup": {"agent_import": "eta_ctrl.agents.MpcAgent"}})
        prepare_run = MagicMock()
        monkeypatch.setattr(ctrl, "prepare_run", prepare_run)

        ctrl.learn(series_name="s", run_name="r")

        prepare_run.assert_not_called()
        assert "Agent MpcAgent does not support learning" in caplog.text


class TestEndToEnd:
    def test_play(self, ctrl, created_envs):
        ctrl.play(series_name="s", run_name="r")

        env = created_envs[0].envs[0]
        assert env.n_episodes == ctrl.config.settings.n_episodes_play
        assert env.n_closed == 1
        assert run_info_of(ctrl).run_info_path.is_file()

    def test_learn_then_load(self, make_ctrl, monkeypatch):
        ctrl = make_ctrl(PPO_OVERWRITE)

        ctrl.learn(series_name="s", run_name="r")

        run_info = run_info_of(ctrl)
        assert run_info.run_model_path.is_file()
        assert list(run_info.models_path.glob("r_*_steps.zip"))

        load_agent = MagicMock(wraps=core_module.load_agent)
        monkeypatch.setattr(core_module, "load_agent", load_agent)
        with ctrl.prepare_run(series_name="s", run_name="r") as run:
            assert isinstance(run.agent, PPO)
        load_agent.assert_called_once()
