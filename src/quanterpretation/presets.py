"""Ready-made suites that ship with the package. Add one by dropping a YAML file in suites/."""

from __future__ import annotations

from importlib.resources import files

DEFAULT_PRESET = "starter"
_FOLDER = files("quanterpretation").joinpath("suites")


def preset_names() -> list[str]:
    return sorted(
        f.name.removesuffix(".yaml") for f in _FOLDER.iterdir() if f.name.endswith(".yaml")
    )


def read_preset(name: str) -> bytes:
    """The suite file, unchanged. `name` must be one of `preset_names()`."""
    return _FOLDER.joinpath(f"{name}.yaml").read_bytes()
