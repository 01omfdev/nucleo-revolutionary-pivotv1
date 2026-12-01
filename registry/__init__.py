from importlib import import_module

__all__ = [
    "SCHEMA",
    "RegistryError",
    "build_registry",
    "check_registry",
    "write_registry",
]


def __getattr__(name):
    if name in __all__:
        return getattr(import_module("registry.build"), name)
    raise AttributeError(f"module 'registry' has no attribute {name!r}")
