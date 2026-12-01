"""Read and write analysis configuration files and route event-local outputs."""

from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar

# Event-local output routing. Reading raw data never requires writing beside it.
_ACTIVE_OUTPUT = ContextVar("mural_analysis_output", default=None)


@contextmanager
def analysis_output_directory(data_dir, output_dir):
    """Temporarily route analysis outputs for one data directory.

    Args:
        data_dir (str or pathlib.Path): Input data directory.
        output_dir (str or pathlib.Path): Event-specific output directory.

    Returns:
        (pathlib.Path): Resolved output directory yielded by the context manager.

    Raises:
        ValueError: If the output equals or is inside the input directory.

    Note:
        Nested contexts restore the previous routing, including on exceptions.
        Only outputs using the routing helpers are redirected.
    """
    source = Path(data_dir).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    if target == source or source in target.parents:
        raise ValueError("Analysis output must not be inside the input data directory")
    token = _ACTIVE_OUTPUT.set((source, target))
    try:
        yield target
    finally:
        _ACTIVE_OUTPUT.reset(token)



import yaml


def load_yaml_config(path):
    """Read a YAML configuration using the safe loader.

    Args:
        path (str or pathlib.Path): Configuration file.

    Returns:
        (object): Deserialized YAML content, or an empty dict for an empty
            file or YAML null value.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    return config


def save_yaml_config(path, config):
    """Write YAML configuration, creating parent directories as needed.

    Args:
        path (str or pathlib.Path): Destination file.
        config (dict): YAML-serializable configuration.

    Note:
        An existing file is replaced.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def burst_output_dir_from_data_dir(burst_dir):
    """Resolve the output directory associated with a data directory.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.

    Returns:
        (pathlib.Path): Active event output directory if the data directory
            matches the current context; otherwise its parent directory.
    """

    active = _ACTIVE_OUTPUT.get()
    if active is not None and Path(burst_dir).expanduser().resolve() == active[0]:
        return active[1]
    return Path(burst_dir).parent


def burst_name_from_data_dir(burst_dir):
    """Return the name of the resolved analysis output directory.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.

    Returns:
        (str): Output directory name, not necessarily the GBM trigger name.
    """

    return burst_output_dir_from_data_dir(burst_dir).name


def burst_config_dir(burst_dir):
    """Return the configuration directory for an analysis.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.

    Returns:
        (pathlib.Path): The ``config`` subdirectory of the output directory.
    """

    return burst_output_dir_from_data_dir(burst_dir) / "config"


def burst_defaults_config_path(burst_dir):
    """Return the path to the analysis defaults configuration file.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.

    Returns:
        (pathlib.Path): Path to ``_defaults.yaml``.
    """

    burst_name = burst_name_from_data_dir(burst_dir)
    return burst_config_dir(burst_dir) / "_defaults.yaml"


def load_burst_defaults(burst_dir):
    """Load the saved analysis defaults configuration.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.

    Returns:
        (dict or None): Saved configuration, or None if the file is absent.
    """

    path = burst_defaults_config_path(burst_dir)

    if not path.exists():
        return None

    return load_yaml_config(path)


def save_burst_defaults(burst_dir, config):
    """Write the analysis defaults configuration.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.
        config (dict): Configuration to save.

    Note:
        Replaces the existing configuration file, if present.
    """

    save_yaml_config(
        burst_defaults_config_path(burst_dir),
        config,
    )

def burst_timing_config_path(burst_dir):
    """Return the path to the timing configuration file.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.

    Returns:
        (pathlib.Path): Path to ``_timing.yaml``.
    """

    burst_name = burst_name_from_data_dir(burst_dir)
    return burst_config_dir(burst_dir) / "_timing.yaml"


def load_burst_timing_config(burst_dir):
    """Load the saved timing configuration.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.

    Returns:
        (dict or None): Saved configuration, or None if the file is absent.
    """

    path = burst_timing_config_path(burst_dir)

    if not path.exists():
        return None

    return load_yaml_config(path)


def save_burst_timing_config(burst_dir, config):
    """Write the timing configuration.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.
        config (dict): Configuration to save.

    Note:
        Replaces the existing configuration file, if present.
    """

    save_yaml_config(
        burst_timing_config_path(burst_dir),
        config,
    )


def burst_spectral_config_path(burst_dir):
    """Return the path to the spectral fit configuration file.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.

    Returns:
        (pathlib.Path): Path to ``_spectral.yaml``.
    """

    burst_name = burst_name_from_data_dir(burst_dir)
    return burst_config_dir(burst_dir) / "_spectral.yaml"


def load_burst_spectral_config(burst_dir):
    """Load the saved spectral fit configuration.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.

    Returns:
        (dict or None): Saved configuration, or None if the file is absent.
    """

    path = burst_spectral_config_path(burst_dir)

    if not path.exists():
        return None

    return load_yaml_config(path)


def save_burst_spectral_config(burst_dir, config):
    """Write the spectral fit configuration.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.
        config (dict): Configuration to save.

    Note:
        Replaces the existing configuration file, if present.
    """

    save_yaml_config(
        burst_spectral_config_path(burst_dir),
        config,
    )