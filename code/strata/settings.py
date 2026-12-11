from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


@dataclass(frozen=True)
class Schedule:
    width: int = 192
    state: int = 64
    blocks: int = 4
    capacity: int = 2
    dropout: float = 0.10
    rate: float = 0.0003
    decay: float = 0.0001
    batch: int = 16
    epochs: int = 40
    strength: float = 1.0
    floor: float = 0.22
    seed: int = 37
    projection: bool = True
    last_only: bool = False
    selective: bool = True
    fisher: bool = True
    sites: str = "ABCDEF"

    def validate(self) -> Schedule:
        import math

        for name in ("width", "state", "blocks", "capacity", "batch", "epochs", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"Invalid integer setting {name}")
        for name in ("projection", "last_only", "selective", "fisher"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Invalid switch {name}")
        for name in ("dropout", "rate", "decay", "strength", "floor"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid numeric setting {name}")
        if self.rate == 0 or self.dropout >= 1:
            raise ValueError("Invalid learning rate or dropout")
        if (
            not self.sites
            or any(x not in "ABCDEF" for x in self.sites)
            or len(set(self.sites)) != len(self.sites)
        ):
            raise ValueError("Invalid accrual order")
        return self

    @classmethod
    def read(cls, path: Path, overrides: list[str]) -> Schedule:
        values: Any = OmegaConf.to_container(
            OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(overrides)), resolve=True
        )
        if not isinstance(values, dict) or set(values) - {f.name for f in fields(cls)}:
            raise ValueError("Unknown schedule fields")
        return cls(**values).validate()

    def ablate(self, name: str) -> Schedule:
        settings: dict[str, dict[str, Any]] = {
            "trajectory": {"last_only": True},
            "guard": {"strength": 0.0},
            "trajectory_guard": {"last_only": True, "strength": 0.0},
            "fixed_step": {"selective": False},
            "single_state": {"capacity": 1},
            "uniform_fisher": {"fisher": False},
            "acquisition": {"projection": False},
            "full": {},
        }
        return replace(self, **settings[name]).validate()
