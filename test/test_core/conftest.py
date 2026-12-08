"""Shared fixtures for the EtaCtrl / EtaCtrlRun / core_utils tests.

The real configuration uses the minimal resources in ``test/resources/core`` (``CoreTestEnv`` and ``ConstantAgent``).
Unit tests of :class:`~eta_ctrl.core.EtaCtrlRun` use a mock agent and scripted fake vectorized environments instead.
RunInfo, StateConfig and single environments come from the shared factories in test/test_envs/base_test_classes.py.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import numpy as np
import pytest
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

from eta_ctrl.config import Config
from eta_ctrl.core import EtaCtrlRun
from eta_ctrl.util.utils import deep_mapping_update

CONFIG_NAME = "config_core.toml"


@pytest.fixture(scope="session")
def core_resources_path(resources_path):
    return resources_path / "core"


@pytest.fixture
def config_overwrite(tmp_path):
    """Factory for config overwrites which always redirect the results into tmp_path."""

    def _config_overwrite(overwrite=None):
        return deep_mapping_update({"paths": {"results_relpath": tmp_path / "results"}}, overwrite or {})

    return _config_overwrite


@pytest.fixture
def core_config(core_resources_path, config_overwrite):
    """Factory for a real Config from the core test resources: ``core_config(overwrite=None) -> Config``."""

    def _core_config(overwrite=None):
        return Config.from_file(
            config_name=CONFIG_NAME,
            root_path=core_resources_path,
            config_relpath=".",
            overwrite=config_overwrite(overwrite),
        )

    return _core_config


@pytest.fixture
def config(core_config):
    return core_config()


@pytest.fixture
def run_info(run_info_factory):
    info, _ = run_info_factory(series="series", name="run")
    info.create_results_folders()
    return info


@pytest.fixture
def mock_agent():
    agent = MagicMock(spec=BaseAlgorithm)
    agent.policy = None
    agent.predict.return_value = (np.array([[0.5]]), None)
    return agent


@pytest.fixture
def fake_vec_env():
    """Factory for a mocked vectorized environment with scripted ``dones``.

    ``fake_vec_env(dones_script, n_envs=1, spec=VecEnv)`` returns a mock whose ``step`` returns the next entry of
    ``dones_script`` (one bool per environment) as dones. Observations are the step counter, so tests can check which
    observations are passed to the agent.
    """

    def _fake_vec_env(dones_script=(), n_envs=1, spec=VecEnv):
        envs = MagicMock(spec=spec)
        envs.num_envs = n_envs
        envs.reset.return_value = np.zeros((n_envs, 1))
        script = iter(dones_script)

        def step(_action):
            step.count += 1
            dones = np.array(next(script), dtype=bool).reshape(n_envs)
            obs = np.full((n_envs, 1), float(step.count))
            return obs, np.zeros(n_envs), dones, [{} for _ in range(n_envs)]

        step.count = 0
        envs.step.side_effect = step
        return envs

    return _fake_vec_env


@pytest.fixture
def make_run(config, run_info, mock_agent, fake_vec_env):
    """Factory for an EtaCtrlRun with mock agent and fake environments; all parts can be replaced."""

    def _make_run(*, config=config, run_info=run_info, agent=mock_agent, environments=None, eval_environments=None):
        if environments is None:
            environments = fake_vec_env()
        return EtaCtrlRun(
            config=config,
            run_info=run_info,
            agent=agent,
            environments=environments,
            eval_environments=eval_environments,
        )

    return _make_run


@pytest.fixture(autouse=True)
def _remove_file_handlers():
    """log_to_file attaches file handlers to the eta_ctrl logger globally; remove them after each test."""
    logger = logging.getLogger("eta_ctrl")
    handlers_before = list(logger.handlers)
    yield
    for handler in list(logger.handlers):
        if handler not in handlers_before and isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()
