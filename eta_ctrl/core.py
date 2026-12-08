from __future__ import annotations

from contextlib import contextmanager
from logging import getLogger
from typing import TYPE_CHECKING

import numpy as np

from eta_ctrl.agents import NonLearningAgent
from eta_ctrl.common import (
    CallbackEnvironment,
    log_net_arch,
    log_run_config,
    log_to_file,
    merge_callbacks,
)
from eta_ctrl.config import Config, RunInfo
from eta_ctrl.util.io_utils import backup_file

from .core_utils import (
    initialize_agent,
    load_agent,
    vectorize_environment,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping
    from typing import Any

    from stable_baselines3.common.base_class import BaseAlgorithm
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.type_aliases import MaybeCallback
    from stable_baselines3.common.vec_env import VecEnv, VecNormalize
    from stable_baselines3.common.vec_env.base_vec_env import VecEnvObs

    from eta_ctrl.util.type_annotations import Path

log = getLogger(__name__)


class EtaCtrl:
    """Set up an experiment from a configuration file and execute optimization runs.

    *EtaCtrl* holds the (immutable) experiment configuration and knows how to build everything a single
    optimization run needs: a :class:`~eta_ctrl.config.RunInfo`, the vectorized environments and the agent.
    Executing a run is the responsibility of :class:`~eta_ctrl.core.EtaCtrlRun`, which :meth:`prepare_run` creates.
    The :meth:`learn` and :meth:`play` methods combine both steps and are the usual entry points.

    :param config_name: Name of configuration file in configuration directory (should be JSON format).
    :param root_path: Root path of the application (the configuration will be interpreted relative to this).
    :param config_overwrite: Dictionary to overwrite selected configurations.
    :param config_relpath: Path to configuration file, relative to root path.
    """

    def __init__(
        self,
        config_name: str,
        root_path: Path | None = None,
        config_overwrite: Mapping[str, Any] | None = None,
        config_relpath: Path | None = None,
    ) -> None:
        #: Configuration of the experiment (immutable, shared by all runs of this experiment).
        self.config: Config = Config.from_file(
            root_path=root_path, config_relpath=config_relpath, config_name=config_name, overwrite=config_overwrite
        )
        log.setLevel(int(self.config.settings.verbose * 10))

    def __str__(self) -> str:
        """Human-readable string representation of EtaCtrl."""
        env_class = self.config.setup.environment_class.__name__
        agent_class = self.config.setup.agent_class.__name__
        return f"EtaCtrl(config='{self.config.config_name}', env={env_class}, agent={agent_class})"

    def __repr__(self) -> str:
        """Developer-friendly string representation of EtaCtrl."""
        settings = self.config.settings
        return (
            f"EtaCtrl(config_name='{self.config.config_name}', root_path='{self.config.root_path}', "
            f"n_envs={settings.n_environments}, evaluation={settings.evaluation is not None})"
        )

    @contextmanager
    def prepare_run(
        self,
        *,
        series_name: str | None = None,
        run_name: str | None = None,
        run_description: str = "",
        reset: bool = False,
        training: bool = False,
    ) -> Generator[EtaCtrlRun, None, None]:
        """Prepare a single optimization run and provide it as a context manager.

        Creating the run info (including its results folders), the environments and the agent happens on entry;
        the environments are closed again when the context exits. Use this if you need access to the prepared
        environments or the agent. :meth:`learn` and :meth:`play` are shortcuts around it.

        :param series_name: Name for a series of runs.
        :param run_name: Name for a specific run.
        :param run_description: Description for a specific run.
        :param reset: If true, back up any existing model and normalization data and initialize them from scratch
              instead of loading them.
        :param training: Should preparation be done for training/learning. Set this to True if you
                         intend to call :meth:`~eta_ctrl.core.EtaCtrlRun.learn`.
        :return: Context manager yielding the prepared :class:`~eta_ctrl.core.EtaCtrlRun`.
        """
        run_info = self._create_run_info(
            series_name if series_name is not None else "",
            run_name if run_name is not None else "",
            run_description,
        )

        with (
            self.prepare_eval_environments(run_info=run_info, training=training) as eval_environments,
            self.prepare_environments(run_info=run_info, training=training, reset=reset) as environments,
        ):
            agent = self.prepare_agent(environments=environments, run_info=run_info, reset=reset)
            yield EtaCtrlRun(
                config=self.config,
                run_info=run_info,
                agent=agent,
                environments=environments,
                eval_environments=eval_environments,
            )

    def _create_run_info(self, series_name: str, run_name: str, run_description: str = "") -> RunInfo:
        """Create the run info of a single run, create its results folders and start logging to file.

        :param series_name: Name for a series of runs.
        :param run_name: Name for a specific run.
        :param run_description: Description for a specific run.
        :return: Run info of the prepared run.
        """
        run_info = RunInfo(
            series=series_name,
            name=run_name,
            description=run_description,
            root_path=self.config.root_path,
            paths=self.config.paths,
        )
        run_info.create_results_folders()

        # Add file handler to parent logger to log the terminal output
        log_to_file(config=self.config, run_info=run_info)

        log.info("Run prepared successfully.")

        return run_info

    def prepare_agent(
        self, *, environments: VecEnv | VecNormalize, run_info: RunInfo, reset: bool = False
    ) -> BaseAlgorithm:
        """Check for an existing model file and load the agent from it, or back it up and create a new agent.

        :param environments: Vectorized environments the agent should be attached to.
        :param run_info: Run info of the run the agent belongs to.
        :param reset: Flag to determine whether an existing model file should be reset. If true, an existing model file
                      is renamed to a timestamped ``.bak`` file (see :func:`~eta_ctrl.util.io_utils.backup_file`) and a
                      new agent is initialized.
        :return: Loaded or newly initialized agent.
        """
        model_path = run_info.run_model_path
        if model_path.is_file() and reset:
            log.info(f"Existing model detected: {model_path}. Reset is active, model will be backed up.")
            backup_file(model_path)
        elif model_path.is_file():
            log.info(f"Existing model detected: {model_path}. Loading model.")

            return load_agent(
                self.config.setup.agent_class,
                environments,
                self.config.settings.agent,
                run_info.run_model_path,
                tensorboard_log=self.config.setup.tensorboard_log,
                log_path=run_info.series_results_path,
            )

        # Initialize the agent if it wasn't loaded from a file
        return initialize_agent(
            self.config.setup.agent_class,
            self.config.setup.policy_class,
            environments,
            self.config.settings.agent,
            self.config.settings.seed,
            tensorboard_log=self.config.setup.tensorboard_log,
            log_path=run_info.series_results_path,
        )

    @contextmanager
    def prepare_environments(
        self, *, run_info: RunInfo, training: bool = True, reset: bool = False
    ) -> Generator[VecEnv | VecNormalize, None, None]:
        """Context manager which creates the environments and closes them after it exits.

        :param run_info: Run info of the run the environments belong to.
        :param training: Should preparation be done for training/learning
        :param reset: Flag to determine whether existing normalization data should be backed up and recreated.
                      If false, it is loaded.
        """
        environments = None
        try:
            environments = self._prepare_environments(run_info=run_info, training=training, reset=reset)
            yield environments
        finally:
            if environments is None:
                log.error("Environment initialization failed.")
            else:
                log.debug("Closing environments.")
                environments.close()

    def _prepare_environments(
        self, *, run_info: RunInfo, training: bool = True, reset: bool = False
    ) -> VecEnv | VecNormalize:
        """Vectorize and prepare the environments.

        :param run_info: Run info of the run the environments belong to.
        :param training: Should preparation be done for training/learning
        :return: Vectorized environments.
        :param reset: Flag to determine whether existing normalization data should be reset. If true, it is backed up
                      and not loaded.
        """
        env_class = self.config.setup.environment_class
        run_info.set_env_info(env_class)

        callback = CallbackEnvironment(self.config.settings.plot_interval)
        # Vectorize the environments
        return vectorize_environment(
            env=env_class,
            run_info=run_info,
            env_settings=self.config.settings.environment,
            callback=callback,
            verbose=self.config.settings.verbose,
            vectorizer=self.config.setup.vectorizer_class,
            n=self.config.settings.n_environments,
            seed=self.config.settings.seed,
            training=training,
            reset=reset,
            monitor_wrapper=self.config.setup.monitor_wrapper,
            norm_wrapper_obs=self.config.setup.norm_wrapper_obs,
            norm_wrapper_reward=self.config.setup.norm_wrapper_reward,
        )

    @contextmanager
    def prepare_eval_environments(
        self, *, run_info: RunInfo, training: bool = True
    ) -> Generator[VecEnv | VecNormalize | None, None, None]:
        """Context manager which creates the evaluation environments and closes them after it exits.

        Evaluation environments are only created for training and if ``settings.evaluation`` is configured,
        otherwise None is yielded.

        :param run_info: Run info of the run the environments belong to.
        :param training: Should preparation be done for training/learning
        """
        if not training or self.config.settings.evaluation is None:
            yield None
            return

        eval_environments = self._prepare_eval_environments(run_info=run_info)
        try:
            yield eval_environments
        finally:
            log.debug("Closing evaluation environments.")
            eval_environments.close()

    def _prepare_eval_environments(self, *, run_info: RunInfo) -> VecEnv | VecNormalize:
        """Vectorize and prepare a single environment for evaluating the agent during learning.

        The environment is wrapped the same way as the training environments, which is required by
        stable_baselines3 to synchronize the normalization statistics before each evaluation.

        :param run_info: Run info of the run the environments belong to.
        :return: Vectorized evaluation environment.
        """
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: PLC0415

        # Copy, because vectorize_environment modifies the settings dictionary
        env_settings = dict(self.config.settings.environment)
        # Evaluate on a separate scenario time range, if configured
        eval_scenario_manager = self.config.settings.eval_scenario_manager
        if eval_scenario_manager is not None:
            env_settings["scenario_manager"] = eval_scenario_manager

        eval_environments = vectorize_environment(
            env=self.config.setup.environment_class,
            run_info=run_info,
            env_settings=env_settings,
            # Evaluation episodes are not rendered
            callback=lambda _env: None,
            verbose=self.config.settings.verbose,
            vectorizer=DummyVecEnv,
            n=1,
            seed=self.config.settings.seed,
            # Keep environment ids unique, so evaluation does not overwrite files of training environments
            env_id_offset=self.config.settings.n_environments,
            training=False,
            # A monitor wrapper is always used, so the reported evaluation rewards are not normalized
            monitor_wrapper=True,
            norm_wrapper_obs=self.config.setup.norm_wrapper_obs,
            norm_wrapper_reward=self.config.setup.norm_wrapper_reward,
        )
        if isinstance(eval_environments, VecNormalize):
            eval_environments.norm_reward = False
        return eval_environments

    def learn(
        self,
        *,
        series_name: str | None = None,
        run_name: str | None = None,
        run_description: str = "",
        reset: bool = False,
        callbacks: MaybeCallback = None,
    ) -> None:
        """Start the learning job for an agent with the specified environment.

        Agents which can't learn (:py:class:`~eta_ctrl.agents.non_learning_agent.NonLearningAgent`, e.g. the MPC agent)
        are skipped with an error message. Use :py:meth:`play` for these agents.

        :param series_name: Name for a series of runs.
        :param run_name: Name for a specific run.
        :param run_description: Description for a specific run.
        :param reset: Indication whether possibly existing models should be reset. If false and a model exists,
                      learning is continued from it (along with any stored normalization data). If true, the existing
                      run model and, if normalization wrappers are enabled, the normalization data are renamed to
                      timestamped ``.bak`` files and learning starts from scratch.
        :param callbacks: Provide additional callbacks to send to the agent.learn() call.
        """
        # For non-learning agents: Skip before environments and agent are set up
        agent_class = self.config.setup.agent_class
        if issubclass(agent_class, NonLearningAgent):
            log.error(f"Agent {agent_class.__name__} does not support learning, skipping learn(). Use play() instead.")
            return

        with self.prepare_run(
            series_name=series_name, run_name=run_name, run_description=run_description, reset=reset, training=True
        ) as run:
            run.learn(callbacks=callbacks)

    def play(self, *, series_name: str | None = None, run_name: str | None = None, run_description: str = "") -> None:
        """Play with previously learned agent model in environment.

        :param series_name: Name for a series of runs.
        :param run_name: Name for a specific run.
        :param run_description: Description for a specific run.
        """
        with self.prepare_run(
            series_name=series_name, run_name=run_name, run_description=run_description, reset=False, training=False
        ) as run:
            run.play()


class EtaCtrlRun:
    """A single, fully prepared optimization run: run info, environments and agent belonging together.

    Instances are created by :meth:`EtaCtrl.prepare_run` and are only valid inside its context, so the
    environments are closed when the context exits.

    :param config: Configuration of the experiment this run belongs to.
    :param run_info: Run info (identity and paths) of this run.
    :param agent: Agent to execute the run with.
    :param environments: Vectorized environments to execute the run in.
    :param eval_environments: Vectorized environments to evaluate the agent in during learning (optional).
    """

    def __init__(
        self,
        config: Config,
        run_info: RunInfo,
        agent: BaseAlgorithm,
        environments: VecEnv | VecNormalize,
        eval_environments: VecEnv | VecNormalize | None = None,
    ) -> None:
        #: Configuration of the experiment this run belongs to.
        self.config = config
        #: Run info (identity and paths) of this run.
        self.run_info = run_info
        #: Agent executing this run.
        self.agent = agent
        #: Vectorized environments of this run.
        self.environments = environments
        #: Vectorized environments for evaluation during learning (None if evaluation is disabled).
        self.eval_environments = eval_environments

    def __str__(self) -> str:
        """Human-readable string representation of EtaCtrlRun."""
        return (
            f"EtaCtrlRun(series='{self.run_info.series}', name='{self.run_info.name}', "
            f"{type(self.agent).__name__} on {self.environments.num_envs} environment(s))"
        )

    def __repr__(self) -> str:
        """Developer-friendly string representation of EtaCtrlRun."""
        from stable_baselines3.common.vec_env import VecNormalize  # noqa: PLC0415

        eval_n_envs = None if self.eval_environments is None else self.eval_environments.num_envs
        return (
            f"EtaCtrlRun(series='{self.run_info.series}', name='{self.run_info.name}', "
            f"agent={type(self.agent).__name__}, n_envs={self.environments.num_envs}, "
            f"normalized={isinstance(self.environments, VecNormalize)}, eval_n_envs={eval_n_envs})"
        )

    def learn(self, callbacks: MaybeCallback = None) -> None:
        """Start the learning job for the agent of this run.

        :param callbacks: Provide additional callbacks to send to the agent.learn() call.
        """
        # Log some information about the agent and configuration
        log_net_arch(self.agent, self.run_info)
        log_run_config(self.config, self.run_info)

        # Total training length and checkpoint interval are derived from the settings.
        total_timesteps = self.config.settings.n_learn_timesteps
        save_freq = self.config.settings.checkpoint_save_freq

        # Set the seed for the environments before starting to learn
        self.environments.seed(self.config.settings.seed)

        # Create Callback for saving model checkpoints
        # Savepoint path is defined as follows (values supplied by CheckpointCallback):
        # save_path / f"{self.name_prefix}_{checkpoint_type}{num_timesteps}_steps.{extension}")
        from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: PLC0415

        callback_learn = merge_callbacks(
            CheckpointCallback(
                save_freq=save_freq,
                save_path=str(self.run_info.models_path),
                name_prefix=self.run_info.name,
            ),
            self._create_eval_callback(),
            callbacks,
        )

        # The experiments are reset before the learning phase begins, start learning
        log.info("Start learning process of agent in environment.")
        try:
            self.agent.learn(
                total_timesteps=total_timesteps,
                callback=callback_learn,
                tb_log_name=self.run_info.name,
            )
        except OSError:
            # Determine the filepath to save the model before it failed (not defined in RunInfo)
            filename = str(
                self.run_info.series_results_path
                / f"{self.run_info.name}_{self.config.paths.model_before_error_filename}"
            )
            log.info(f"Saving model to file: {filename}.")
            self.agent.save(filename)
            raise

        try:
            log.debug("Resetting environment one more time to call environment callback one last time.")
            self.environments.reset()
        except ValueError as e:
            msg = "An error occurred when the environment is resetting."
            raise ValueError(msg) from e

        self._save_model()
        log.info(f"Learning finished: {self.run_info.series} / {self.run_info.name}")

    def _create_eval_callback(self) -> EvalCallback | None:
        """Create the callback which evaluates the agent with deterministic actions during learning.

        The callback saves the evaluation results and the best model (and its normalization data) to
        :attr:`RunInfo.eval_path <eta_ctrl.config.RunInfo.eval_path>`.

        :return: Evaluation callback or None if evaluation is disabled.
        """
        evaluation = self.config.settings.evaluation
        if evaluation is None or self.eval_environments is None:
            return None

        from stable_baselines3.common.callbacks import EvalCallback  # noqa: PLC0415

        from eta_ctrl.common.sb3_extensions.callbacks import SaveVecNormalizeCallback  # noqa: PLC0415

        # EvalCallback counts calls of the vectorized environment and each call steps all training environments.
        steps_between_evals = self.config.settings.steps_per_episode * evaluation.eval_every_x_episodes
        eval_freq = max(steps_between_evals // self.environments.num_envs, 1)

        return EvalCallback(
            self.eval_environments,
            callback_on_new_best=SaveVecNormalizeCallback(self.run_info.best_vec_normalize_path),
            n_eval_episodes=evaluation.n_eval_episodes,
            eval_freq=eval_freq,
            log_path=str(self.run_info.eval_path),
            best_model_save_path=str(self.run_info.eval_path),
            deterministic=True,
            verbose=self.agent.verbose,
        )

    def _save_model(self) -> None:
        """Save the agent's model file and, if the environments are normalized, the normalization data."""
        log.debug(f"Saving model to file: {self.run_info.run_model_path}.")
        self.agent.save(self.run_info.run_model_path)

        from stable_baselines3.common.vec_env import VecNormalize  # noqa: PLC0415

        if isinstance(self.environments, VecNormalize):
            log.debug(f"Saving environment normalization data to file: {self.run_info.vec_normalize_path}.")
            self.environments.save(str(self.run_info.vec_normalize_path))

    def play(self) -> None:
        """Play with the agent of this run in its environments."""
        # Log some information about the agent and configuration
        log_net_arch(self.agent, self.run_info)
        log_run_config(self.config, self.run_info)

        n_episodes_stop = self.config.settings.n_episodes_play

        # Reset the environments before starting to play
        try:
            log.debug("Resetting environments before starting to play.")
            observations = self._reset_envs()
        except Exception:
            log.exception("Resetting environments failed")
            raise
        n_episodes = 0

        log.debug("Start playing process of agent in environment.")

        _round_actions = self.config.settings.round_actions
        _scale_actions = self.config.settings.scale_actions if self.config.settings.scale_actions is not None else 1

        while n_episodes < n_episodes_stop:
            try:
                observations, dones = self._play_step(_round_actions, _scale_actions, observations)
            except BaseException as e:
                log.exception(
                    "Exception occurred during an environment step. Aborting and trying to reset environments."
                )
                try:
                    observations = self._reset_envs()
                except BaseException as followup_exception:
                    raise e from followup_exception
                log.debug("Environment reset successful - re-raising exception")
                raise

            n_episodes += sum(dones)

    def _play_step(
        self, _round_actions: int | None, _scale_actions: float, observations: VecEnvObs
    ) -> tuple[VecEnvObs, np.ndarray]:
        # set policy prediction to deterministic for playing; type: ignore
        # Type ignored because typing in eta_ctrl is bad
        action, _ = self.agent.predict(observation=observations, deterministic=True)  # type: ignore[arg-type]
        # Round and scale actions if required
        if _round_actions is not None:
            action = np.round(action * _scale_actions, _round_actions)
        else:
            action *= _scale_actions

        observations, _rewards, dones, _ = self.environments.step(action)
        return observations, dones

    def _reset_envs(self) -> VecEnvObs:
        """Reset the environment before and afterwards when the play and learn function is calling.

        :return: Observations after reset.
        """
        log.debug("Resetting environments.")

        self.environments.seed(self.config.settings.seed)
        return self.environments.reset()
