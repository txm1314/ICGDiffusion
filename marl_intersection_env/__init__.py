from .intersection_env import MultiAgentIntersectionEnv

__all__ = ["DangerSeed", "MultiAgentIntersectionEnv", "extract_danger_seeds"]


def __getattr__(name):
    if name in {"DangerSeed", "extract_danger_seeds"}:
        from .seed_extractor import DangerSeed, extract_danger_seeds

        return {"DangerSeed": DangerSeed, "extract_danger_seeds": extract_danger_seeds}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
