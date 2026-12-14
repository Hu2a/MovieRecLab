"""Strict project configuration; local paths live only in ignored .env."""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetConfig(StrictModel):
    name: str = "ml-1m"
    root: Path

    @field_validator("name")
    @classmethod
    def known_dataset(cls, value: str) -> str:
        if value not in {"ml-1m", "ml-latest-small"}:
            raise ValueError("dataset.name must be ml-1m or ml-latest-small")
        return value


class ArtifactsConfig(StrictModel):
    root: Path


class SplitConfig(StrictModel):
    quantiles: tuple[float, float, float] = (0.6, 0.8, 0.9)

    @field_validator("quantiles")
    @classmethod
    def ordered(cls, values):
        if not 0 < values[0] < values[1] < values[2] < 1:
            raise ValueError("quantiles must be strictly increasing inside (0,1)")
        return values


class RecallConfig(StrictModel):
    routes: list[str]
    limit: int = Field(gt=0)
    fused_limit: int = Field(gt=0)


class ItemCFConfig(StrictModel):
    neighbor_limit: int = Field(default=100, gt=0, strict=True)
    history_limit: int = Field(default=100, gt=0, strict=True)


class MFConfig(StrictModel):
    dimension: int = Field(default=64, gt=0, strict=True)
    batch_size: int = Field(default=1024, gt=0, strict=True)
    max_epochs: int = Field(default=20, gt=0, strict=True)
    learning_rate: float = Field(default=0.001, gt=0)
    regularization: float = Field(default=1e-5, ge=0)


class AppConfig(StrictModel):
    protocol_id: str
    seed: int = Field(ge=0)
    dataset: DatasetConfig
    artifacts: ArtifactsConfig
    split: SplitConfig
    positive_threshold: float = Field(ge=0.5, le=5)
    negative_ratio: int = Field(gt=0)
    recall: RecallConfig
    coarse_limit: int = Field(gt=0)
    fine_limit: int = Field(gt=0)
    mmr_lambda: float = Field(ge=0, le=1)
    k: int = Field(gt=0)
    feature_version: str
    mf: MFConfig = Field(default_factory=MFConfig)
    itemcf: ItemCFConfig = Field(default_factory=ItemCFConfig)


def load_config(path: Path) -> AppConfig:
    path = path.resolve()
    load_dotenv(path.parent.parent / ".env", override=False)
    raw = os.path.expandvars(path.read_text(encoding="utf-8"))
    if "${" in raw:
        raise ValueError("Unresolved environment variable; fill root .env first")
    config = AppConfig.model_validate(yaml.safe_load(raw))
    for directory in (config.dataset.root, config.artifacts.root):
        if not directory.is_absolute():
            raise ValueError("Local data/artifact roots must be absolute")
    repo = path.parent.parent
    for directory in (config.dataset.root.resolve(), config.artifacts.root.resolve()):
        if directory.is_relative_to(repo):
            raise ValueError("Data and artifacts must stay outside repository")
    if config.artifacts.root.resolve().is_relative_to(config.dataset.root.resolve()):
        raise ValueError("Artifacts must not be written inside source dataset directory")
    return config
