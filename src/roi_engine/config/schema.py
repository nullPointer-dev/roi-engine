"""The configuration schema: everything industry-specific is declared here, never in code.

Every model forbids unknown keys, so a typo fails loudly instead of being ignored.
Cross-references (a driver's pool, a rule's outcome label, a currency the fx table
must know) are checked once the inheritance chain is resolved.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from roi_engine.config.simulation import SimulationConfig
from roi_engine.dsl import Condition
from roi_engine.formula import FormulaError, parse_value
from roi_engine.models import DERIVED_SIGNALS, Category, Outcome

MergePolicy = Literal["sum", "last", "concat"]
_DURATION = re.compile(r"^(\d+[smhd])+$")
_DURATION_PART = re.compile(r"(\d+)([smhd])")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
CANONICAL = frozenset(o.value for o in Outcome)


def parse_duration(text: str) -> int:
    """'30m' -> 1800, '1h30m' -> 5400."""
    if not _DURATION.match(text):
        raise ValueError(f"{text!r} is not a duration like 45s, 30m, 2h or 1d")
    return sum(int(n) * _UNIT_SECONDS[u] for n, u in _DURATION_PART.findall(text))


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- signals, lifecycle


class LoopDetection(Strict):
    method: Literal["embedding", "sequence"]
    source: str = Field(
        description="The signal holding the turns (embedding) or the step (sequence)."
    )
    threshold: float = Field(
        default=0.85,
        ge=0,
        le=1,
        description="embedding only: similarity at which a later turn counts as a repeat.",
    )


class SignalsConfig(Strict):
    merge: dict[str, MergePolicy] = Field(
        default_factory=dict,
        description="Per-signal merge policy. Unlisted: numbers sum, lists concat, others last.",
    )
    loop_detection: LoopDetection | None = None
    ml_text: str | None = Field(default=None, description="The text field the ML classifier reads.")
    turn_tokens: str | None = Field(
        default=None, description="Per-turn token counts, used to price the waste of a loop."
    )

    @field_validator("merge")
    @classmethod
    def _not_derived(cls, v: dict[str, MergePolicy]) -> dict[str, MergePolicy]:
        clash = sorted(set(v) & set(DERIVED_SIGNALS))
        if clash:
            raise ValueError(f"{', '.join(clash)} are derived by the engine and cannot be merged")
        return v


class SignalLabel(Strict):
    """How a signal reads in a sentence. `noun` names it ("similarity between turns");
    `verb` says it as something transactions do, for counts and yes/no signals
    ("repeat a step", "time out"); `unit` follows its numbers ("min")."""

    noun: str
    verb: str | None = None
    unit: str | None = None


def _signal_label(v: object) -> object:
    return {"noun": v} if isinstance(v, str) else v


class Lifecycle(Strict):
    terminal_when: Condition | None = None
    close_after_idle: str | None = None

    @field_validator("close_after_idle")
    @classmethod
    def _duration(cls, v: str | None) -> str | None:
        if v is not None:
            parse_duration(v)
        return v

    @property
    def idle_seconds(self) -> int | None:
        return parse_duration(self.close_after_idle) if self.close_after_idle else None


class DeriveRule(Strict):
    value: str
    when: Condition


class HandlingModeRule(Strict):
    mode: str
    when: Condition


# ---------------------------------------------------------------- classification


class OutcomesConfig(Strict):
    custom_labels: dict[str, Outcome] = Field(
        default_factory=dict, description="Industry labels mapped onto the five canonical outcomes."
    )

    @field_validator("custom_labels")
    @classmethod
    def _no_shadowing(cls, v: dict[str, Outcome]) -> dict[str, Outcome]:
        clash = sorted(set(v) & CANONICAL)
        if clash:
            raise ValueError(f"custom labels cannot reuse canonical outcome names: {clash}")
        return v


class ClassificationRule(Strict):
    id: str | None = None
    outcome: str = Field(description="A canonical outcome or a custom label.")
    when: Condition
    verify_with_ml: bool = False
    reason: str | None = Field(default=None, description="One line shown on the receipt.")


BEHAVIOURS = ("rephrased", "escalated", "negative", "recontacted")
"""What a person does after the reply, as the classifier reads it. The kinds are the
engine's; which signal carries each one is the config's."""


class MLFeatures(Strict):
    """The classifier's inputs, all named here: the request (a list signal gives its
    first item), the reply (`signals.ml_text`), and behaviour after the reply."""

    request: str | None = Field(default=None, description="Signal holding the request.")
    behaviour: dict[Literal["rephrased", "escalated", "negative", "recontacted"], str] = Field(
        default_factory=dict,
        description="Behaviour kind -> the signal that carries it (a flag or a 0..1 score).",
    )


class CorpusSpec(Strict):
    """The labelled training corpus generated from the simulation's templates."""

    size: int = Field(default=3000, ge=100, description="Examples, half success, half wrong.")
    label_noise: float = Field(default=0.04, ge=0, le=0.2, description="Share of labels flipped.")


class JudgeConfig(Strict):
    """The LLM judge for the classifier's uncertain band, through an OpenAI-compatible API
    (OpenRouter by default)."""

    models: list[str] = Field(
        min_length=1,
        description=(
            "Model ids in order of preference: the first answers, the rest are fallbacks. "
            "An older config's single `model` is read as a one-item list."
        ),
    )
    batch_size: int = Field(
        default=10, ge=1, le=50, description="Items judged in one request, all from one journey."
    )
    price_in: float = Field(ge=0, description="Per million input tokens, in `currency`.")
    price_out: float = Field(ge=0, description="Per million output tokens, in `currency`.")
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    owner_team: str | None = Field(default=None, description="Owner of the judge's cost line.")
    policies: dict[str, str] = Field(
        default_factory=dict,
        description="What a correct reply must do, by journey; `*` for any other journey.",
    )

    @model_validator(mode="before")
    @classmethod
    def _one_model(cls, data: Any) -> Any:
        if isinstance(data, dict) and "model" in data:
            data = dict(data)
            if "models" in data:
                raise ValueError("give either model or models, not both")
            data["models"] = [data.pop("model")]
        return data


class MLConfig(Strict):
    wrong_classifier: Literal["rules", "sklearn", "llm_judge"] = "rules"
    review_threshold: float = Field(default=0.6, ge=0, le=1)
    rubric: str | None = None
    features: MLFeatures = Field(default_factory=MLFeatures)
    review_cost: float = Field(
        default=0.0,
        ge=0,
        description=(
            "What deciding one uncertain transaction costs (a person's check), in the "
            "reporting currency; the classifier's thresholds weigh it against mistakes."
        ),
    )
    min_precision: float = Field(
        default=0.8, gt=0, le=1, description="Lowest precision allowed on automatic wrong calls."
    )
    band_cost: float | None = Field(
        default=None,
        ge=0,
        description=(
            "What sending one reply to the band costs with the judge in front of a person: "
            "the judge's price per item plus the share it passes on times `review_cost`. "
            "Without it the band costs a person's check, `review_cost`."
        ),
    )
    corpus: CorpusSpec = Field(default_factory=CorpusSpec)
    expected_wrong_share: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description=(
            "The share of the replies the classifier reads that are wrong in normal traffic. "
            "A business assumption, like a penalty: the classifier is trained on a balanced "
            "corpus and its probabilities are shifted to this prior."
        ),
    )
    judge: JudgeConfig | None = None


class Fallback(Strict):
    outcome: Outcome = Outcome.NO_ANSWER
    status: Literal["needs_review"] = "needs_review"


class ClassificationConfig(Strict):
    rules: list[ClassificationRule] = Field(default_factory=list)
    ml: MLConfig = Field(default_factory=MLConfig)
    fallback: Fallback = Field(default_factory=Fallback)


# ---------------------------------------------------------------- costs

_CURRENCY = r"^[A-Z]{3}$"


class _Driver(Strict):
    name: str
    category: Category
    owner_team: str | None = Field(
        default=None, description="Team that owns this cost. Default: the transaction's team."
    )
    label: str | None = None


class PerUnitDriver(_Driver):
    type: Literal["per_unit"]
    signal: str
    rate: float = Field(ge=0)
    per: float = Field(default=1, gt=0)
    currency: str | None = Field(default=None, pattern=_CURRENCY)
    reconcile_pool: str | None = Field(
        default=None, description="A `measured` pool this cost is reconciled against."
    )


class RateByKeyDriver(_Driver):
    type: Literal["rate_by_key"]
    signal: str
    key: str = Field(description="The field whose value picks the rate.")
    rates: dict[str, float]
    default_rate: float | None = Field(default=None, ge=0)
    per: float = Field(default=1, gt=0)
    currency: str | None = Field(default=None, pattern=_CURRENCY)


class FixedDriver(_Driver):
    type: Literal["fixed"]
    amount: float = Field(ge=0)
    currency: str | None = Field(default=None, pattern=_CURRENCY)


class AllocatedDriver(_Driver):
    type: Literal["allocated"]
    pool: str


CostDriver = Annotated[
    PerUnitDriver | RateByKeyDriver | FixedDriver | AllocatedDriver,
    Field(discriminator="type"),
]

PoolMethod = Literal["capacity", "by_driver", "equal_split", "weighted", "measured"]


class CostPool(Strict):
    name: str
    category: Category
    method: PoolMethod
    driver_signal: str | None = None
    capacity_units: float | None = Field(default=None, gt=0)
    estimate_monthly: float | None = Field(default=None, ge=0)
    expected_volume: float | None = Field(default=None, gt=0)
    expected_units: float | None = Field(default=None, gt=0)
    weights: dict[str, float] = Field(default_factory=dict)
    default_weight: float = Field(default=1, ge=0)
    currency: str | None = Field(default=None, pattern=_CURRENCY)
    owner_team: str | None = None
    label: str | None = None

    @model_validator(mode="after")
    def _method_fields(self) -> CostPool:
        m = self.method
        if m in ("capacity", "by_driver") and not self.driver_signal:
            raise ValueError(f"pool {self.name!r}: method {m} needs driver_signal")
        if m == "measured":
            return self
        if self.estimate_monthly is None:
            raise ValueError(f"pool {self.name!r}: needs estimate_monthly until actuals arrive")
        if m == "capacity" and self.capacity_units is None:
            raise ValueError(f"pool {self.name!r}: method capacity needs capacity_units")
        if m == "by_driver" and self.expected_units is None and self.expected_volume is None:
            raise ValueError(
                f"pool {self.name!r}: by_driver needs expected_units or expected_volume"
            )
        if m in ("equal_split", "weighted") and self.expected_volume is None:
            raise ValueError(f"pool {self.name!r}: method {m} needs expected_volume")
        return self


# ---------------------------------------------------------------- value, aggregation


class ValueRule(Strict):
    id: str | None = None
    type: str = Field(default="*", description="A transaction type, or * for any.")
    outcome: str = Field(description="A canonical outcome or a custom label.")
    channel: str | None = None
    journey: str | None = None
    modality: str | None = None
    value: float | str = Field(description="A number, or a safe formula over signals.")
    label: str | None = None

    @field_validator("value")
    @classmethod
    def _parses(cls, v: float | str) -> float | str:
        try:
            parse_value(v)
        except FormulaError as exc:
            raise ValueError(str(exc)) from None
        return v


class AggregationConfig(Strict):
    team_value_split: Literal["cost_share", "primary"] = "cost_share"


class ComparisonConfig(Strict):
    baseline_outcome: Outcome = Outcome.ERRORED


class Assumption(Strict):
    economics_of: dict[str, str] = Field(
        min_length=1,
        description=(
            "Dimensions whose observed economics the triggered transactions would take, "
            "e.g. {handling_mode: ai_then_human} or {channel: web_chat}."
        ),
    )


class Scenario(Strict):
    """A fix to suggest, with its saving computed by re-pricing the transactions it
    would change at the observed economics of the alternative."""

    id: str
    title: str = Field(description="The action, in words: shown as the fix.")
    segment: Condition = Field(description="Which transactions the fix is about.")
    trigger: Condition | None = Field(
        default=None, description="Which of them it would change; all of them if omitted."
    )
    assume: Assumption
    compare_with: Condition | None = Field(
        default=None,
        description=(
            "Where the assumed economics are observed; the segment if omitted. E.g. a "
            "voice segment compares with the same type on chat."
        ),
    )


class AnomalyConfig(Strict):
    window_days: int = Field(default=14, ge=3, description="Trailing days a day is compared with.")
    z: float = Field(default=3.0, gt=0, description="How many standard deviations count.")


class InsightsConfig(Strict):
    scenarios: list[Scenario] = Field(default_factory=list)
    anomalies: AnomalyConfig = Field(default_factory=AnomalyConfig)


# ---------------------------------------------------------------- the whole file

DerivedDimension = Literal["journey", "channel", "team"]


class IndustryConfig(Strict):
    """A fully resolved industry configuration (after `extends` is applied)."""

    version: int = Field(ge=1)
    effective_from: date
    extends: list[str] = Field(default_factory=list)
    label: str | None = Field(
        default=None, description="Display name, e.g. for the industry select."
    )
    labels: dict[str, str] = Field(
        default_factory=dict, description="Display names for values such as journeys or teams."
    )
    signal_labels: dict[str, SignalLabel] = Field(
        default_factory=dict,
        description=(
            "How signals read in plain-language conditions: a noun, or {noun, verb, unit}. "
            "A plain string is the noun."
        ),
    )

    @field_validator("signal_labels", mode="before")
    @classmethod
    def _signal_labels(cls, v: object) -> object:
        return {k: _signal_label(x) for k, x in v.items()} if isinstance(v, dict) else v

    currency: str = Field(pattern=_CURRENCY, description="The reporting currency.")
    locale: str = "en-US"
    timezone: str = "UTC"
    fx: dict[str, Annotated[float, Field(gt=0)]] = Field(
        default_factory=dict,
        description="How many units of the reporting currency one unit of each key is worth.",
    )
    signals: SignalsConfig = Field(default_factory=SignalsConfig)
    lifecycle: Lifecycle = Field(default_factory=Lifecycle)
    derive: dict[DerivedDimension, list[DeriveRule]] = Field(default_factory=dict)
    handling_mode: list[HandlingModeRule] = Field(default_factory=list)
    transaction_types: list[str] = Field(min_length=1)
    channels: list[str] = Field(
        default_factory=list, description="Known channels. Others are accepted and counted."
    )
    outcomes: OutcomesConfig = Field(default_factory=OutcomesConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    cost_drivers: list[CostDriver] = Field(default_factory=list)
    cost_pools: list[CostPool] = Field(default_factory=list)
    value_rules: list[ValueRule] = Field(default_factory=list)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    comparison: ComparisonConfig = Field(default_factory=ComparisonConfig)
    insights: InsightsConfig = Field(default_factory=InsightsConfig)
    simulation: SimulationConfig | None = Field(
        default=None, description="Used only by the demo data generator."
    )

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f"unknown timezone {v!r}") from None
        return v

    def outcome_of(self, label: str) -> Outcome:
        """Map a canonical outcome or a custom label onto its canonical outcome."""
        if label in CANONICAL:
            return Outcome(label)
        return self.outcomes.custom_labels[label]

    @model_validator(mode="after")
    def _cross_references(self) -> IndustryConfig:
        errors: list[str] = []
        labels = CANONICAL | set(self.outcomes.custom_labels)

        for i, rule in enumerate(self.classification.rules):
            rule.id = rule.id or f"rule_{i + 1}"
            if rule.outcome not in labels:
                errors.append(f"classification.rules[{i}]: unknown outcome {rule.outcome!r}")
        _unique([r.id for r in self.classification.rules], "classification rule id", errors)

        for i, vr in enumerate(self.value_rules):
            vr.id = vr.id or f"value_{i + 1}"
            if vr.outcome not in labels:
                errors.append(f"value_rules[{i}]: unknown outcome {vr.outcome!r}")
            if vr.type != "*" and vr.type not in self.transaction_types:
                errors.append(f"value_rules[{i}]: unknown transaction type {vr.type!r}")
        _unique([v.id for v in self.value_rules], "value rule id", errors)

        if self.simulation is not None:
            for tname, spec in self.simulation.types.items():
                for rname, recipe in spec.recipes.items():
                    if recipe.outcome is not None and recipe.outcome not in labels:
                        errors.append(
                            f"simulation.types.{tname}.recipes.{rname}: "
                            f"unknown outcome {recipe.outcome!r}"
                        )

        pools = {p.name: p for p in self.cost_pools}
        _unique([p.name for p in self.cost_pools], "cost pool", errors)
        _unique([d.name for d in self.cost_drivers], "cost driver", errors)
        currencies: set[str] = set()
        pooled = [d.pool for d in self.cost_drivers if isinstance(d, AllocatedDriver)]
        for pool_name in sorted({p for p in pooled if pooled.count(p) > 1}):
            errors.append(f"pool {pool_name!r} is allocated by more than one driver")
        for d in self.cost_drivers:
            if isinstance(d, AllocatedDriver):
                pool = pools.get(d.pool)
                if pool is None:
                    errors.append(f"cost driver {d.name!r}: unknown pool {d.pool!r}")
                elif pool.method == "measured":
                    errors.append(
                        f"cost driver {d.name!r}: pool {d.pool!r} is measured, not allocated"
                    )
                elif pool.category != d.category:
                    errors.append(f"cost driver {d.name!r}: category differs from pool {d.pool!r}")
            elif isinstance(d, PerUnitDriver) and d.reconcile_pool is not None:
                pool = pools.get(d.reconcile_pool)
                if pool is None or pool.method != "measured":
                    errors.append(
                        f"cost driver {d.name!r}: reconcile_pool {d.reconcile_pool!r} "
                        "must name a pool with method: measured"
                    )
            if not isinstance(d, AllocatedDriver) and d.currency:
                currencies.add(d.currency)
        currencies |= {p.currency for p in self.cost_pools if p.currency}
        judge = self.classification.ml.judge
        if judge is not None:
            currencies.add(judge.currency)
        for cur in sorted(currencies - {self.currency} - set(self.fx)):
            errors.append(f"currency {cur} is used but fx has no rate for it into {self.currency}")

        if errors:
            raise ValueError("; ".join(errors))
        return self


def _unique(names: list[str | None], what: str, errors: list[str]) -> None:
    seen: set[str] = set()
    for n in names:
        if n is None:
            continue
        if n in seen:
            errors.append(f"duplicate {what} {n!r}")
        seen.add(n)


LIBRARY_KEYS = frozenset(IndustryConfig.model_fields) - {"effective_from"}
"""A shared library or modality file may set any industry key (and `version`)."""
