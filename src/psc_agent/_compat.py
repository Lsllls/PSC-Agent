"""Compatibility base models supporting both Pydantic 2.x and Pydantic v1.10+."""

from __future__ import annotations

import json
from typing import Any, TypeVar

import pydantic
from pydantic import BaseModel

PYDANTIC_MAJOR_GE_2 = int(pydantic.__version__.split(".", 1)[0]) >= 2
_T = TypeVar("_T", bound="CompatModel")

if PYDANTIC_MAJOR_GE_2:
    from pydantic import ConfigDict

    class CompatModel(BaseModel):
        model_config = ConfigDict(extra="forbid")

    class CompatFrozenModel(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")

    class CompatIgnoreModel(BaseModel):
        model_config = ConfigDict(extra="ignore")

else:
    class CompatModel(BaseModel):
        class Config:
            extra = "forbid"

        def model_dump(self, *, mode: str = "python", **kwargs: Any) -> dict[str, Any]:
            if mode == "json":
                return json.loads(self.json(**kwargs))
            return self.dict(**kwargs)

        def model_dump_json(self, **kwargs: Any) -> str:
            return self.json(**kwargs)

        @classmethod
        def model_validate(cls: type[_T], obj: Any) -> _T:
            return cls.parse_obj(obj)

        @classmethod
        def model_validate_json(cls: type[_T], raw: str | bytes) -> _T:
            return cls.parse_raw(raw)

    class CompatFrozenModel(CompatModel):
        class Config:
            allow_mutation = False
            extra = "forbid"
            frozen = True

    class CompatIgnoreModel(CompatModel):
        class Config:
            extra = "ignore"
