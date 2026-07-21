"""Part decomposition RL environment migration package."""

__all__ = ["split_mesh_plane", "DEFAULT_GEOM_OPTS"]


def __getattr__(name):
    if name in __all__:
        from .engine import DEFAULT_GEOM_OPTS, split_mesh_plane

        return {
            "split_mesh_plane": split_mesh_plane,
            "DEFAULT_GEOM_OPTS": DEFAULT_GEOM_OPTS,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
