"""Benchmark dataset schema and loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Category = Literal["single_hop", "multi_hop", "relationship", "comparison", "unanswerable"]


class RelevantPage(BaseModel):
    doc_name: str
    page: int = Field(ge=1)


class BenchmarkQuestion(BaseModel):
    id: str
    question: str
    expected_answer: str
    answer_keywords: list[str] = Field(default_factory=list)
    category: Category
    relevant_docs: list[str] = Field(default_factory=list)
    relevant_pages: list[RelevantPage] = Field(default_factory=list)
    source_snippets: list[str] = Field(default_factory=list)
    annotation: str = "author-annotated"

    @field_validator("relevant_pages")
    @classmethod
    def _answerable_has_gold(cls, v, info):
        if info.data.get("category") != "unanswerable" and not v:
            raise ValueError("answerable questions need at least one relevant page")
        return v

    @property
    def gold_pages(self) -> set[tuple[str, int]]:
        return {(p.doc_name, p.page) for p in self.relevant_pages}


class BenchmarkDataset(BaseModel):
    name: str
    description: str
    corpus: list[str]
    questions: list[BenchmarkQuestion]


def load_dataset(path: Path) -> BenchmarkDataset:
    ds = BenchmarkDataset.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
    ids = [q.id for q in ds.questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in dataset")
    return ds
