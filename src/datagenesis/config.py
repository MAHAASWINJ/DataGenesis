"""All configuration: environment settings and validated experiment configs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DG_", env_file=".env", extra="ignore")

    home: Path = Path("workspace")
    database_url: str = ""
    log_level: str = "INFO"
    log_json: bool = False
    mlflow_enabled: bool = False
    mlflow_uri: str = ""
    threads: int = 0
    max_upload_mb: int = 512
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.home / 'datagenesis.db').resolve().as_posix()}"

    @property
    def tracking_uri(self) -> str:
        return self.mlflow_uri or f"sqlite:///{(self.home / 'mlflow.db').resolve().as_posix()}"


@lru_cache
def settings() -> Settings:
    s = Settings()
    s.home.mkdir(parents=True, exist_ok=True)
    return s


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TrainConfig(Strict):
    arch: Literal["resnet18", "efficientnet_b0", "vit_tiny"] = "resnet18"
    width: int = Field(64, ge=4, le=128, description="Base channels of ResNet-18; 64 is the standard model")
    steps: int = Field(400, ge=1)
    batch_size: int = Field(64, ge=2)
    lr: float = Field(0.05, gt=0)
    optimizer: Literal["sgd", "adamw"] = "sgd"
    weight_decay: float = Field(5e-4, ge=0)
    warmup_fraction: float = Field(0.1, ge=0, lt=1)
    label_smoothing: float = Field(0.0, ge=0, lt=1)
    crop_pad: int = Field(2, ge=0)
    flip: bool = True
    eval_every: int = Field(100, ge=1)
    early_stop_patience: int = Field(0, ge=0, description="Evaluations without improvement; 0 disables")
    checkpoint_every: int = Field(100, ge=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 0


class AdeaWeights(Strict):
    """Prior weights. Equal by default: with no evidence, no signal is preferred over another."""

    uncertainty: float = Field(1.0, ge=0)
    diversity: float = Field(1.0, ge=0)
    rarity: float = Field(1.0, ge=0)
    difficulty: float = Field(1.0, ge=0)
    redundancy: float = Field(1.0, ge=0)
    noise: float = Field(1.0, ge=0)

    @model_validator(mode="after")
    def _some_signal(self) -> AdeaWeights:
        if sum(self.model_dump().values()) <= 0:
            raise ValueError("at least one ADEA weight must be positive")
        return self


class AdeaConfig(Strict):
    weights: AdeaWeights = AdeaWeights()
    adapt: bool = True
    adapt_rate: float = Field(1.0, ge=0, description="Step size of the multiplicative weight update")
    adapt_bounds: tuple[float, float] = (0.25, 4.0)
    knn: int = Field(10, ge=1)
    clusters: int = Field(0, ge=0, description="0 chooses sqrt(pool size / 2), capped at 256")
    redundancy_quantile: float = Field(0.9, ge=0, lt=1)
    difficulty_ema: float = Field(0.5, ge=0, le=1, description="Share of the newest round in the average")
    noise_threshold: float = Field(0.7, ge=0, le=1)
    exclude_flagged: bool = True
    prune_fraction: float = Field(0.05, ge=0, le=0.5)
    cooldown: float = Field(0.5, ge=0, description="Utility penalty for samples of a rolled-back round")


class AugmentConfig(Strict):
    enabled: bool = False
    max_fraction: float = Field(0.1, ge=0, le=0.5, description="Synthetic share of the training version")
    per_parent: int = Field(2, ge=1)
    min_confidence: float = Field(0.3, ge=0, le=1, description="Model must still see the label this strongly")
    max_parent_noise: float = Field(0.5, ge=0, le=1)
    mix_probability: float = Field(0.3, ge=0, le=1, description="Share made by same-class interpolation")


Strategy = Literal["full", "random", "class_balanced", "uncertainty", "diversity", "clean_balanced", "adea"]


class EvolutionConfig(Strict):
    strategy: Strategy = "adea"
    initial_size: int = Field(500, ge=2)
    add_per_round: int = Field(250, ge=1)
    rounds: int = Field(3, ge=0)
    max_train_size: int = Field(0, ge=0, description="0 means no cap")
    time_budget_s: float = Field(0, ge=0, description="0 means no cap")
    patience: int = Field(0, ge=0, description="Stop after this many rounds without a new best; 0 disables")
    rollback: bool = True
    tolerance: float = Field(0.0, ge=0, description="Allowed drop in validation macro-F1 before rollback")
    seed: int = 0
    adea: AdeaConfig = AdeaConfig()
    augment: AugmentConfig = AugmentConfig()
    train: TrainConfig = TrainConfig()


class CorruptionConfig(Strict):
    """Controlled damage to the *training* data of a real dataset, so that detection can be scored."""

    pool_size: int = Field(0, ge=0)
    imbalance_ratio: float = Field(1.0, ge=1, description="Largest class / smallest class, exponential profile")
    label_noise: float = Field(0.0, ge=0, lt=1)
    duplicate_fraction: float = Field(0.0, ge=0, lt=1)
    val_size: int = Field(0, ge=0)
    test_size: int = Field(0, ge=0)
    seed: int = 0


class BenchmarkConfig(Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    dataset: str
    seeds: list[int] = [0, 1, 2]
    strategies: list[Strategy] = ["full", "random", "class_balanced", "uncertainty", "diversity", "clean_balanced", "adea"]
    ablations: list[str] = []
    corruption: CorruptionConfig = CorruptionConfig()
    evolution: EvolutionConfig = EvolutionConfig(rollback=False)

    @model_validator(mode="after")
    def _known_ablations(self) -> BenchmarkConfig:
        known = {f"no_{k}" for k in AdeaWeights.model_fields} | {"no_adaptation", "with_synthetic", "with_rollback"}
        if bad := set(self.ablations) - known:
            raise ValueError(f"unknown ablations {sorted(bad)}; choose from {sorted(known)}")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be non-empty and unique")
        return self


def load_yaml[T: BaseModel](path: Path, model: type[T]) -> T:
    data: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return model.model_validate(data)
