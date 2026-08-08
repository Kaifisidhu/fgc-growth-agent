"""A non-Turing-complete mathematical feature language.

The growth agent may compose bounded numerical expressions, but expressions
cannot perform I/O, allocate unbounded memory, loop, import modules, or change
capabilities. This is the only automatically activatable structural growth path.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import math
from typing import Any
import numpy as np

from .benchmark import METRICS
from .policy import CapabilityPolicy


_ALLOWED_OPS = {
    "feature", "const", "add", "sub", "mul", "div", "min", "max",
    "one_minus", "square", "sqrt", "log1p", "clip01",
}


class FeatureValidationError(ValueError):
    pass


def expression_depth(expr: dict[str, Any]) -> int:
    args = expr.get("args", [])
    if not args:
        return 1
    return 1 + max(expression_depth(a) for a in args)


def validate_expression(expr: dict[str, Any], policy: CapabilityPolicy) -> None:
    if not isinstance(expr, dict):
        raise FeatureValidationError("expression must be an object")
    op = expr.get("op")
    if op not in _ALLOWED_OPS:
        raise FeatureValidationError(f"operation not allowed: {op}")
    if expression_depth(expr) > policy.max_feature_depth:
        raise FeatureValidationError("feature expression exceeds maximum depth")
    if op == "feature":
        if expr.get("name") not in METRICS:
            raise FeatureValidationError("unknown base feature")
        return
    if op == "const":
        value = expr.get("value")
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise FeatureValidationError("invalid constant")
        if abs(float(value)) > 10:
            raise FeatureValidationError("constant out of bounds")
        return
    args = expr.get("args")
    unary = {"one_minus", "square", "sqrt", "log1p", "clip01"}
    expected = 1 if op in unary else 2
    if not isinstance(args, list) or len(args) != expected:
        raise FeatureValidationError(f"{op} requires {expected} arguments")
    for arg in args:
        validate_expression(arg, policy)


def eval_expression(expr: dict[str, Any], base: np.ndarray) -> np.ndarray:
    op = expr["op"]
    if op == "feature":
        return base[..., METRICS.index(expr["name"])]
    if op == "const":
        return np.full(base.shape[:-1], float(expr["value"]), dtype=float)
    values = [eval_expression(a, base) for a in expr.get("args", [])]
    if op == "add":
        out = values[0] + values[1]
    elif op == "sub":
        out = values[0] - values[1]
    elif op == "mul":
        out = values[0] * values[1]
    elif op == "div":
        out = values[0] / (1.0 + np.abs(values[1]))
    elif op == "min":
        out = np.minimum(values[0], values[1])
    elif op == "max":
        out = np.maximum(values[0], values[1])
    elif op == "one_minus":
        out = 1.0 - values[0]
    elif op == "square":
        out = np.square(values[0])
    elif op == "sqrt":
        out = np.sqrt(np.maximum(values[0], 0.0))
    elif op == "log1p":
        out = np.log1p(np.maximum(values[0], 0.0))
    elif op == "clip01":
        out = np.clip(values[0], 0.0, 1.0)
    else:  # pragma: no cover
        raise FeatureValidationError(f"unsupported op {op}")
    return np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)


def expression_id(expr: dict[str, Any]) -> str:
    return json.dumps(expr, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class FeatureProgram:
    expressions: tuple[dict[str, Any], ...] = ()

    def validate(self, policy: CapabilityPolicy) -> None:
        if len(self.expressions) > policy.max_feature_terms:
            raise FeatureValidationError("too many feature terms")
        seen: set[str] = set()
        for expr in self.expressions:
            validate_expression(expr, policy)
            eid = expression_id(expr)
            if eid in seen:
                raise FeatureValidationError("duplicate feature expression")
            seen.add(eid)

    def transform(self, base: np.ndarray, policy: CapabilityPolicy) -> np.ndarray:
        self.validate(policy)
        x = np.asarray(base, dtype=float)
        if x.shape[-1] != len(METRICS):
            raise FeatureValidationError("base matrix has wrong feature count")
        if not self.expressions:
            return x
        extra = np.stack([eval_expression(expr, x) for expr in self.expressions], axis=-1)
        return np.concatenate([x, extra], axis=-1)

    def to_dict(self) -> dict[str, Any]:
        return {"expressions": list(self.expressions)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureProgram":
        return cls(tuple(payload.get("expressions", [])))


def f(name: str) -> dict[str, Any]:
    return {"op": "feature", "name": name}


def op(name: str, *args: dict[str, Any]) -> dict[str, Any]:
    return {"op": name, "args": list(args)}


def default_feature_library() -> tuple[dict[str, Any], ...]:
    """Safe candidate interactions motivated by FGC theory and prior failures."""
    r = f("rfgc")
    g = f("fgc")
    t = f("threshold_rfgc")
    e = f("entropic_rfgc")
    s = f("empowerment_log_support")
    c = f("cost")
    return (
        op("mul", r, t),
        op("mul", g, r),
        op("div", r, c),
        op("div", t, c),
        op("mul", s, op("one_minus", op("clip01", r))),
        op("mul", e, t),
        op("sub", r, c),
        op("sub", t, c),
        op("min", r, t),
        op("square", r),
        op("square", t),
        op("mul", r, op("one_minus", op("clip01", c))),
    )
