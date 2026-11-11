from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar

# Event-local output routing. Reading raw data never requires writing beside it.
_ACTIVE_OUTPUT = ContextVar("mural_analysis_output", default=None)


@contextmanager
def analysis_output_directory(data_dir, output_dir):
    """Route every config/plot generated for one event to its owned directory.

    Nested calls restore the previous setting, including on exceptions.  The
    output root must be separate from the source data and its parent.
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
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    return config


def save_yaml_config(path, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def burst_output_dir_from_data_dir(burst_dir):
    active = _ACTIVE_OUTPUT.get()
    if active is not None and Path(burst_dir).expanduser().resolve() == active[0]:
        return active[1]
    return Path(burst_dir).parent


def burst_name_from_data_dir(burst_dir):
    return burst_output_dir_from_data_dir(burst_dir).name


def burst_config_dir(burst_dir):
    return burst_output_dir_from_data_dir(burst_dir) / "config"


def burst_defaults_config_path(burst_dir):
    burst_name = burst_name_from_data_dir(burst_dir)
    return burst_config_dir(burst_dir) / "_defaults.yaml"


def load_burst_defaults(burst_dir):
    path = burst_defaults_config_path(burst_dir)

    if not path.exists():
        return None

    return load_yaml_config(path)


def save_burst_defaults(burst_dir, config):
    save_yaml_config(
        burst_defaults_config_path(burst_dir),
        config,
    )

def burst_timing_config_path(burst_dir):
    burst_name = burst_name_from_data_dir(burst_dir)
    return burst_config_dir(burst_dir) / "_timing.yaml"


def load_burst_timing_config(burst_dir):
    path = burst_timing_config_path(burst_dir)

    if not path.exists():
        return None

    return load_yaml_config(path)


def save_burst_timing_config(burst_dir, config):
    save_yaml_config(
        burst_timing_config_path(burst_dir),
        config,
    )


def burst_spectral_config_path(burst_dir):
    burst_name = burst_name_from_data_dir(burst_dir)
    return burst_config_dir(burst_dir) / "_spectral.yaml"


def load_burst_spectral_config(burst_dir):
    path = burst_spectral_config_path(burst_dir)

    if not path.exists():
        return None

    return load_yaml_config(path)


def save_burst_spectral_config(burst_dir, config):
    save_yaml_config(
        burst_spectral_config_path(burst_dir),
        config,
    )