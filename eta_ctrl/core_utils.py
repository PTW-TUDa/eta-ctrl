from __future__ import annotations

import inspect
import pathlib
from functools import partial
from typing import TYPE_CHECKING

from eta_ctrl.util.io_utils import backup_file

if TYPE_CHECKING:
    from collections.abc import Callable

    from gymnasium import Env
    from stable_baselines3.common.base_class import BaseAlgorithm, BasePolicy
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

    from eta_ctrl.config import RunInfo
    from eta_ctrl.envs import BaseEnv
    from eta_ctrl.util.type_annotations import AlgoSettings, EnvSettings, Path
from logging import getLogger

log = getLogger(__name__)


def vectorize_environment(
    env: type[BaseEnv],
    run_info: RunInfo,
    env_settings: EnvSettings,
    callback: Callable[[BaseEnv], None],
    verbose: int = 2,
    vectorizer: type[DummyVecEnv | SubprocVecEnv] | None = None,
    n: int = 1,
    seed: int | None = None,
    *,
    env_id_offset: int = 0,
    training: bool = False,
    reset: bool = False,
    monitor_wrapper: bool = False,
    norm_wrapper_obs: bool = False,
    norm_wrapper_reward: bool = False,
) -> VecNormalize | VecEnv:
    """Vectorize the environment and automatically apply normalization wrappers if configured.

    :param env: Environment class which will be instantiated and vectorized.
    :param run_info: Configuration for a specific optimization run.
    :param env_settings: Configuration settings dictionary for the environment which is being initialized.
    :param callback: Callback to call with an environment instance.
    :param verbose: Logging verbosity to use in the environment.
    :param vectorizer: Vectorizer class to use for vectorizing the environments.
    :param n: Number of vectorized environments to create.
    :param env_id_offset: Offset added to the environment ids (which start at 1). Use this to keep ids unique when
                          creating additional environments, e.g. for evaluation.
    :param training: Flag to identify whether the environment should be initialized for training or playing. If true,
                     it will be initialized for training.
    :param reset: Should new normalization data be created? If true, and a normalization wrapper is used, an
                  existing normalization file is backed up (see
                  :func:`~eta_ctrl.util.io_utils.backup_file`) and a fresh normalization wrapper is created
                  instead of loading the stored running averages.
    :param norm_wrapper_obs: Flag to determine whether observations from the environments should be normalized.
    :param norm_wrapper_reward: Flag to determine whether rewards from the environments should be normalized.
    :return: Vectorized environments, possibly also wrapped in a normalizer.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize  # noqa: PLC0415

    if vectorizer is None:
        vectorizer = DummyVecEnv

    # Create the vectorized environment
    log.debug("Trying to vectorize the environment.")
    # Ensure n is one, if the DummyVecEnv is used (it doesn't support more than one)
    if vectorizer is DummyVecEnv and n != 1:
        n = 1
        log.warning("Setting number of environments to 1 because DummyVecEnv (default) is used.")

    # Copy the settings to avoid mutating the (shared) configuration
    env_settings = dict(env_settings)
    verbose = env_settings.pop("verbose", verbose)

    # Create the vectorized environment
    def create_env(env_id: int) -> Env:
        env_id += 1 + env_id_offset
        return env(env_id=env_id, run_info=run_info, verbose=verbose, callback=callback, seed=seed, **env_settings)

    envs: VecEnv | VecNormalize
    envs = vectorizer([partial(create_env, i) for i in range(n)])

    # The VecMonitor knows the ep_reward and so this can be logged to tensorboard
    if monitor_wrapper:
        envs = VecMonitor(envs)

    # Automatically normalize the input features
    if norm_wrapper_obs or norm_wrapper_reward:
        # check if normalization data is available and load it if possible, otherwise
        # create a new normalization wrapper. On reset, the existing data is backed up and not loaded.
        if reset and run_info.vec_normalize_path.is_file():
            log.info("Reset is active. Existing normalization data will be backed up.")
            backup_file(run_info.vec_normalize_path)

        if run_info.vec_normalize_path.is_file():
            log.info(
                f"Normalization data detected. Loading running averages into normalization wrapper: \n"
                f"\t {run_info.vec_normalize_path}"
            )
            envs = VecNormalize.load(str(run_info.vec_normalize_path), envs)
            envs.training = training
            envs.norm_obs = norm_wrapper_obs
            envs.norm_reward = norm_wrapper_reward
        else:
            log.info("No Normalization data detected.")
            envs = VecNormalize(envs, training=training, norm_obs=norm_wrapper_obs, norm_reward=norm_wrapper_reward)

    return envs


def _check_tensorboard_log(tensorboard_log: bool, log_path: Path | None) -> dict[str, str]:
    """Create necessary arguments for tensorboard logging if required

    :param tensorboard_log: Flag to enable logging to tensorboard.
    :param log_path: Path for tensorboard log. Online required if logging is true
    :return: Kwargs for the agent.
    """
    if tensorboard_log:
        if log_path is None:
            msg = "If tensorboard logging is enabled, a path for results must be specified as well."
            raise ValueError(msg)
        _log_path = pathlib.Path(log_path)
        log.info(f"Tensorboard logging is enabled. Log file: {_log_path}")
        log.info(
            f"Please run the following command in the console to start tensorboard: \n"
            f'tensorboard --logdir "{_log_path}" --port 6006'
        )
        return {"tensorboard_log": str(_log_path)}
    return {}


def initialize_agent(
    algo: type[BaseAlgorithm],
    policy: type[BasePolicy],
    envs: VecEnv | VecNormalize,
    algo_settings: AlgoSettings,
    seed: int | None = None,
    *,
    tensorboard_log: bool = False,
    log_path: Path | None = None,
) -> BaseAlgorithm:
    """Initialize a new agent (algorithm).

    :param algo: Algorithm to initialize.
    :param policy: The policy that should be used by the algorithm.
    :param envs: The environment which the algorithm operates on.
    :param algo_settings: Additional settings for the algorithm.
    :param seed: Random seed to be used by the algorithm.
    :param tensorboard_log: Flag to enable logging to tensorboard.
    :param log_path: Path for tensorboard log. Online required if logging is true
    :return: Initialized agent.
    """
    log.debug(f"Trying to initialize agent: {algo.__name__}")

    # tensorboard logging
    algo_kwargs = _check_tensorboard_log(tensorboard_log, log_path)

    # check if the agent takes all the default parameters.
    # Copy the settings to avoid mutating the (shared) configuration
    algo_settings = dict(algo_settings)
    algo_settings.setdefault("seed", seed)

    algo_params = inspect.signature(algo).parameters
    if "seed" not in algo_params and inspect.Parameter.VAR_KEYWORD not in {p.kind for p in algo_params.values()}:
        del algo_settings["seed"]
        log.warning(
            f"'seed' is not a valid parameter for agent {algo.__name__}. This default parameter will be ignored."
        )

    # create agent instance
    return algo(policy=policy, env=envs, **algo_settings, **algo_kwargs)  # type: ignore[arg-type]


def load_agent(
    algo: type[BaseAlgorithm],
    envs: VecEnv | VecNormalize,
    algo_settings: AlgoSettings,
    model_path: Path,
    *,
    tensorboard_log: bool = False,
    log_path: Path | None = None,
) -> BaseAlgorithm:
    """Load an existing agent from its saved model file.

    :param algo: Algorithm type of the agent to be loaded.
    :param envs: The environment which the algorithm operates on.
    :param algo_settings: Additional settings for the algorithm.
    :param model_path: Path to the model file to load the agent from.
    :param tensorboard_log: Flag to enable logging to tensorboard.
    :param log_path: Path for tensorboard log. Online required if logging is true
    :return: Loaded agent.
    """
    log.debug(f"Trying to load existing agent from model file: {model_path}")
    _model_path = model_path if isinstance(model_path, pathlib.Path) else pathlib.Path(model_path)

    if not _model_path.exists():
        msg = f"Model couldn't be loaded. Path not found: {_model_path}"
        raise OSError(msg)

    # tensorboard logging
    algo_kwargs = _check_tensorboard_log(tensorboard_log, log_path)

    try:
        agent = algo.load(_model_path, envs, **algo_settings, **algo_kwargs)  # type: ignore[arg-type]
        log.debug("Agent loaded successfully.")
    except OSError as e:
        msg = f"Model couldn't be loaded: {e.strerror}. Filename: {e.filename}"
        raise OSError(msg) from e

    return agent
