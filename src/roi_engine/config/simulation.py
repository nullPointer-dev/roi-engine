"""The `simulation:` block: how the demo data generator produces an industry's traffic.

Used only by `roi_engine.simulate` (the generator) and, in phase 5, live mode.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


Dist = Any
"""A constant, or one of {uniform: [a, b]}, {normal: [mean, sd]}, {lognormal: [mu, sigma]},
{choice: {value: weight}}, {chance: p} (a boolean), {text: pool}; numbers may add
`round: n`, `min` and `max`."""


class TurnSpec(_Strict):
    pool: str = Field(description="Text pool for the user's turns.")
    count: tuple[int, int] = (1, 3)
    repeat: tuple[int, int] = Field(
        default=(0, 0), description="How many times the first question is asked again."
    )
    tokens: Dist = Field(default=0, description="Tokens per turn, recorded in turn_tokens.")


class Recipe(_Strict):
    weight: float = Field(gt=0)
    turns: TurnSpec | None = None
    steps: list[str] | None = Field(default=None, description="Process steps, in order.")
    each_event: dict[str, Dist] = Field(default_factory=dict)
    signals: dict[str, Dist] = Field(default_factory=dict, description="On the last event.")
    terminal: bool = Field(default=True, description="False: the transaction just goes quiet.")
    channels: dict[str, float] | None = None
    label: Literal["success", "wrong"] | None = Field(
        default=None, description="Adds the reply text to the labelled set for the classifier."
    )
    outcome: str | None = Field(
        default=None,
        description=(
            "The outcome this recipe is written to produce (canonical or a custom label): "
            "ground truth for evaluating the whole classification chain on a hold-out set."
        ),
    )


class TypeSpec(_Strict):
    share: float = Field(gt=0)
    channels: dict[str, float] | None = None
    recipes: dict[str, Recipe]


class Spike(_Strict):
    dates: tuple[date, date] | None = None
    days_ago: tuple[int, int] | None = None
    transaction_types: list[str] | None = None
    weights: dict[str, float] = Field(description="Recipe name -> weight multiplier.")

    @model_validator(mode="after")
    def _when(self) -> Spike:
        if (self.dates is None) == (self.days_ago is None):
            raise ValueError("a spike needs either dates or days_ago")
        return self


class ActualsSpec(_Strict):
    utilisation: dict[str, float] = Field(
        default_factory=dict, description="Capacity pools: share of paid capacity used."
    )
    default_utilisation: float = Field(default=0.87, gt=0, le=1)
    invoice_gap: float = Field(default=0.02, description="Measured pools: invoice above measured.")
    noise: float = Field(default=0.02, ge=0)


class SimulationConfig(_Strict):
    daily_volume: float = Field(gt=0, description="Transactions per day at SEED_SCALE=1.")
    weekend_factor: float = Field(default=1.0, ge=0)
    hours: tuple[int, int] = Field(default=(7, 23), description="Local hours with traffic.")
    gap_minutes: tuple[float, float] = Field(default=(0.5, 3), description="Between events.")
    tenant: str = "default"
    modality: str | None = None
    channels: dict[str, float]
    terminal_signals: dict[str, Any] = Field(default_factory=dict)
    channel_signals: dict[str, dict[str, Dist]] = Field(
        default_factory=dict, description="Signals on every event of one channel."
    )
    types: dict[str, TypeSpec]
    texts: dict[str, list[str]] = Field(default_factory=dict)
    fills: dict[str, list[str]] = Field(default_factory=dict)
    spikes: list[Spike] = Field(default_factory=list)
    actuals: ActualsSpec = Field(default_factory=ActualsSpec)

    @model_validator(mode="after")
    def _references(self) -> SimulationConfig:
        problems = []
        for tname, t in self.types.items():
            for rname, r in t.recipes.items():
                if r.turns and r.turns.pool not in self.texts:
                    problems.append(f"{tname}.{rname}: unknown text pool {r.turns.pool!r}")
                for name, spec in {**r.signals, **r.each_event}.items():
                    if isinstance(spec, dict) and "text" in spec and spec["text"] not in self.texts:
                        problems.append(
                            f"{tname}.{rname}.{name}: unknown text pool {spec['text']!r}"
                        )
        if problems:
            raise ValueError("; ".join(problems))
        return self
