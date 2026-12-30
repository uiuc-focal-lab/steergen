"""steergen — policy compilation and extendability monitoring."""

__version__ = "0.1.0"

__all__ = ["Steer", "Map", "Refused"]


def __getattr__(name: str):
    # Lazily, so `import src.core...` does not load the runtime.
    if name in __all__:
        from . import steer
        return getattr(steer, name)
    raise AttributeError(name)
