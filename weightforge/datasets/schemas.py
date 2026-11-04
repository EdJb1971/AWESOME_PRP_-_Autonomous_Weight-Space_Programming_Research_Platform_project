"""Private import records and deliberately separate public projections."""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

Split = Literal["dev", "val", "test"]


class ConversationTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    user: str = Field(min_length=1, max_length=4096)
    target: str = Field(min_length=1, max_length=4096)
    challenge: bool = False


class DatasetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1] = 1
    split: Split = "dev"
    task: Literal["completion", "choice", "lm", "conversation"] = "completion"
    prompt: str = Field(min_length=1, max_length=16384)
    target: str | None = Field(None, min_length=1, max_length=4096)
    choices: list[str] | None = Field(None, min_length=2, max_length=32)
    label: int | None = Field(None, ge=0, le=31)
    contrast: str | None = Field(None, min_length=1, max_length=4096)
    turns: list[ConversationTurn] | None = Field(None, min_length=1, max_length=8)
    history_policy: Literal["carry", "reset"] = "carry"
    example_id: str | None = Field(None, min_length=1, max_length=128)
    group_id: str | None = Field(None, min_length=1, max_length=128)
    relation: Literal["direct", "inverse", "paraphrase", "neighbourhood", "multi_hop", "other"] | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def infer_choice_task(cls, value):
        if isinstance(value, dict):
            if "schema_version" in value and type(value["schema_version"]) is not int:
                raise ValueError("schema_version must be an integer")
            if "task" not in value and ("choices" in value or "label" in value):
                return {**value, "task": "choice"}
        return value

    @model_validator(mode="after")
    def validate_record(self):
        if self.task != "conversation" and self.turns is not None:
            raise ValueError("turns require conversation task")
        if self.task != "completion" and self.contrast is not None:
            raise ValueError("contrast requires completion task")
        if self.task == "completion":
            if self.target is None or self.choices is not None or self.label is not None:
                raise ValueError("completion requires only target")
        elif self.task == "choice":
            if self.target is not None or self.choices is None or self.label is None or self.label >= len(self.choices):
                raise ValueError("choice requires choices and a valid zero-based label")
            if any(not choice or len(choice) > 4096 for choice in self.choices):
                raise ValueError("invalid choice text")
            if len(set(self.choices)) != len(self.choices):
                raise ValueError("duplicate choices")
        elif self.task == "conversation":
            if not self.turns or self.target is not None or self.choices is not None or self.label is not None:
                raise ValueError("conversation requires turns and no top-level answers")
        elif self.target is not None or self.choices is not None or self.label is not None:
            raise ValueError("lm accepts prompt only")
        encoded = json.dumps(self.metadata, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode("utf-8")) > 4096:
            raise ValueError("metadata exceeds 4096 bytes")
        return self


class DatasetInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1] = 1
    dataset_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    name: str = Field(min_length=1, max_length=120)
    records: int = Field(ge=1)
    canonical_bytes: int = Field(ge=1)
    splits: dict[Split, int]
    tasks: dict[Literal["completion", "choice", "lm", "conversation"], int]

    @model_validator(mode="after")
    def validate_counts(self):
        if set(self.splits) != {"dev", "val", "test"} or not {"completion", "choice", "lm"} <= set(self.tasks):
            raise ValueError("missing count categories")
        for counts in (self.splits, self.tasks):
            if any(value < 0 for value in counts.values()) or sum(counts.values()) != self.records:
                raise ValueError("invalid counts")
        return self


class DatasetImportResult(BaseModel):
    dataset: DatasetInfo
    deduplicated: bool


class DatasetList(BaseModel):
    items: list[DatasetInfo]
    total: int
    offset: int
    limit: int


class PublicExample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Never copy imported IDs, choices, targets, labels, relation or metadata.
    example_id: str
    prompt: str


class DatasetExamples(BaseModel):
    dataset_id: str
    split: Split
    items: list[PublicExample]
    total: int
    offset: int
    limit: int
