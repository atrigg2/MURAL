"""Mission adapter routing for detector-aware MURAL preprocessing."""

from importlib import import_module

# Additional missions register a module implementing open_detector_tte() and
# merge_detector_sources(). Background and timing modules remain mission-blind.
_ADAPTER_MODULES = {
    ("fermi", "gbm"): "mural.missions.fermi_gbm.adapter",
}


def get_adapter(spec):
    key = (spec.mission, spec.instrument)
    module = _ADAPTER_MODULES.get(key)
    if module is None:
        raise NotImplementedError(
            f"No MURAL adapter registered for {spec.mission}/{spec.instrument}"
        )
    return import_module(module)
