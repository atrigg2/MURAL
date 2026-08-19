from pathlib import Path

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
    return Path(burst_dir).parent


def burst_name_from_data_dir(burst_dir):
    return burst_output_dir_from_data_dir(burst_dir).name


def burst_config_dir(burst_dir):
    return burst_output_dir_from_data_dir(burst_dir) / "config"


def burst_defaults_config_path(burst_dir):
    burst_name = burst_name_from_data_dir(burst_dir)
    return burst_config_dir(burst_dir) / f"{burst_name}_defaults.yaml"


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
    return burst_config_dir(burst_dir) / f"{burst_name}_timing.yaml"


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
    return burst_config_dir(burst_dir) / f"{burst_name}_spectral.yaml"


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