from __future__ import annotations

import json
import textwrap
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from roi_engine.config import (
    ConfigError,
    MemorySource,
    load_dir,
    parse_document,
    resolve,
    resolved_diff,
    rollback_text,
    select_version,
    text_diff,
)
from roi_engine.config.resolve import deep_merge, validate_all
from roi_engine.config.schema import IndustryConfig, parse_duration
from tests.conftest import BASIC, ROOT, config_from_yaml

LIB_V1 = """
version: 1
cost_drivers:
  - {name: tokens, category: infra, type: per_unit, signal: tokens, rate: 1.0, per: 1000, currency: USD}
  - {name: calls, category: infra, type: per_unit, signal: calls, rate: 0.1}
"""
LIB_V2 = LIB_V1.replace("version: 1", "version: 2").replace("rate: 1.0", "rate: 2.0")

CHILD = """
version: {version}
effective_from: {effective}
extends: [_shared/prices@v{pin}]
currency: INR
timezone: Asia/Kolkata
fx: {{USD: 80}}
transaction_types: [ask]
cost_drivers:
  - {{name: calls, rate: 0.2}}
  - {{name: fixed_fee, category: labour, type: fixed, amount: 1}}
value_rules:
  - {{outcome: success, value: 1}}
"""


def source(*children: tuple[int, str, int]) -> MemorySource:
    docs = [parse_document("_shared/prices", LIB_V1), parse_document("_shared/prices", LIB_V2)]
    for version, effective, pin in children:
        docs.append(
            parse_document("ind", CHILD.format(version=version, effective=effective, pin=pin))
        )
    return MemorySource(docs)


def test_inheritance_merges_named_lists_child_wins():
    rc = resolve("ind", 1, source((1, "2026-01-01", 1)))
    drivers = {d.name: d for d in rc.config.cost_drivers}
    assert list(drivers) == ["tokens", "calls", "fixed_fee"]  # parent order, then new names
    assert drivers["calls"].rate == 0.2  # child override merged into the parent item
    assert drivers["calls"].signal == "calls"  # untouched keys inherited
    assert rc.lineage == ("_shared/prices@v1", "ind@v1")
    assert rc.config.version == 1


def test_pinned_extends_isolate_shared_changes():
    src = source((1, "2026-01-01", 1), (2, "2026-02-01", 2))
    v1, v2 = resolve("ind", 1, src), resolve("ind", 2, src)
    rate = lambda rc: next(d for d in rc.config.cost_drivers if d.name == "tokens").rate
    assert rate(v1) == 1.0  # still pinned to the old library
    assert rate(v2) == 2.0
    assert v1.hash != v2.hash
    # The same content resolves to the same hash.
    assert resolve("ind", 1, src).hash == v1.hash


def test_unpinned_extends_is_rejected():
    src = MemorySource(
        [
            parse_document("_shared/prices", LIB_V1),
            parse_document(
                "ind", CHILD.format(version=1, effective="2026-01-01", pin=1).replace("@v1", "")
            ),
        ]
    )
    with pytest.raises(ConfigError, match="must pin a version"):
        resolve("ind", 1, src)


def test_missing_parent_and_cycles_fail_loudly():
    with pytest.raises(ConfigError, match="does not exist"):
        resolve(
            "ind",
            1,
            MemorySource(
                [parse_document("ind", CHILD.format(version=1, effective="2026-01-01", pin=9))]
            ),
        )
    a = parse_document("_shared/a", "version: 1\nextends: ['_shared/b@v1']\n")
    b = parse_document("_shared/b", "version: 1\nextends: ['_shared/a@v1']\n")
    ind = parse_document(
        "ind", "version: 1\neffective_from: 2026-01-01\nextends: ['_shared/a@v1']\n"
    )
    with pytest.raises(ConfigError, match="cycle"):
        resolve("ind", 1, MemorySource([a, b, ind]))


def test_library_with_unknown_keys_is_rejected():
    lib = parse_document("_shared/prices", "version: 1\nprices: {a: 1}\n")
    child = parse_document("ind", CHILD.format(version=1, effective="2026-01-01", pin=1))
    with pytest.raises(ConfigError, match="unknown keys: prices"):
        resolve("ind", 1, MemorySource([lib, child]))


def test_deep_merge_rules():
    assert deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}) == {"a": {"x": 1, "y": 3}}
    assert deep_merge({"rules": [1, 2]}, {"rules": [3]}) == {"rules": [3]}  # ordered lists replace
    base = {"a": [{"name": "n", "v": 1}]}
    deep_merge(base, {"a": [{"name": "n", "v": 2}]})
    assert base == {"a": [{"name": "n", "v": 1}]}  # inputs untouched


def test_validation_errors_are_readable():
    bad = BASIC.replace("rate: 0.5", "rate: -1").replace("value: 3", "value: \"__import__('os')\"")
    bad = bad.replace("currency: USD", "currency: usd\nunknown_key: 1")
    with pytest.raises(ConfigError) as exc:
        config_from_yaml(bad)
    text = exc.value.render()
    assert "currency:" in text
    assert "unknown_key: Extra inputs are not permitted" in text
    assert "cost_drivers[0].rate" in text
    assert "value_rules[0].value" in text


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        (("outcome: success, value: 3", "outcome: great, value: 3"), "unknown outcome 'great'"),
        (
            ("    - {id: ok, outcome: success", "    - {id: ok, outcome: nope"),
            "unknown outcome 'nope'",
        ),
        (
            ("{outcome: success, value: 3}", "{type: nope, outcome: success, value: 3}"),
            "unknown transaction type",
        ),
        (("rate: 0.5}", "rate: 0.5, currency: EUR}"), "currency EUR is used but fx has no rate"),
        (("id: err", "id: ok"), "duplicate classification rule id 'ok'"),
        (("close_after_idle: 30m", "close_after_idle: soon"), "not a duration"),
        (("timezone: UTC", "timezone: Mars/Base"), "unknown timezone"),
        (("merge: {status: last}", "merge: {loop_score: sum}"), "derived by the engine"),
        (
            (
                "transaction_types: [ask, buy]",
                "transaction_types: [ask, buy]\noutcomes: {custom_labels: {success: wrong}}",
            ),
            "cannot reuse canonical",
        ),
    ],
)
def test_cross_reference_errors(patch, message):
    with pytest.raises(ConfigError, match=message):
        config_from_yaml(BASIC.replace(*patch))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            "  - {name: a, category: infra, type: allocated, pool: nowhere}",
            "unknown pool 'nowhere'",
        ),
        (
            "  - {name: a, category: infra, type: allocated, pool: bill}",
            "is measured, not allocated",
        ),
        ("  - {name: a, category: labour, type: allocated, pool: staff}", "category differs"),
        (
            "  - {name: a, category: infra, type: per_unit, signal: s, rate: 1, reconcile_pool: staff}",
            "must name a pool with method: measured",
        ),
        (
            "  - {name: a, category: infra, type: allocated, pool: staff}\n"
            "  - {name: b, category: infra, type: allocated, pool: staff}",
            "more than one driver",
        ),
    ],
)
def test_pool_reference_errors(extra, message):
    text = BASIC.replace(
        "value_rules:",
        "cost_pools:\n"
        "  - {name: bill, category: infra, method: measured}\n"
        "  - {name: staff, category: infra, method: equal_split, estimate_monthly: 10, expected_volume: 10}\n"
        "value_rules:",
    ).replace("    signal: calls, rate: 0.5}", "    signal: calls, rate: 0.5}")
    text = text.replace(
        "  - {name: calls, category: infra, type: per_unit, signal: calls, rate: 0.5}",
        "  - {name: calls, category: infra, type: per_unit, signal: calls, rate: 0.5}\n" + extra,
    )
    with pytest.raises(ConfigError, match=message):
        config_from_yaml(text)


@pytest.mark.parametrize(
    ("pool", "message"),
    [
        (
            "{name: p, category: infra, method: capacity, estimate_monthly: 1, capacity_units: 1}",
            "needs driver_signal",
        ),
        (
            "{name: p, category: infra, method: capacity, driver_signal: m, estimate_monthly: 1}",
            "needs capacity_units",
        ),
        (
            "{name: p, category: infra, method: equal_split, expected_volume: 1}",
            "needs estimate_monthly",
        ),
        (
            "{name: p, category: infra, method: by_driver, driver_signal: m, estimate_monthly: 1}",
            "expected_units or",
        ),
        (
            "{name: p, category: infra, method: weighted, estimate_monthly: 1}",
            "needs expected_volume",
        ),
    ],
)
def test_pool_method_requirements(pool, message):
    with pytest.raises(ConfigError, match=message):
        config_from_yaml(BASIC.replace("value_rules:", f"cost_pools:\n  - {pool}\nvalue_rules:"))


def test_parse_errors():
    with pytest.raises(ConfigError, match="not valid YAML"):
        parse_document("x", "a: [1, 2")
    with pytest.raises(ConfigError, match="must be a mapping"):
        parse_document("x", "- 1\n- 2\n")
    with pytest.raises(ConfigError, match="whole number"):
        parse_document("x", "version: two\n")
    with pytest.raises(ConfigError, match="does not match the file name"):
        parse_document("x", "version: 2\n", version=3)


def test_version_selection():
    src = source((1, "2026-01-01", 1), (2, "2026-03-01", 1), (3, "2026-03-01", 2))
    versions = [resolve("ind", v, src) for v in (1, 2, 3)]
    at = lambda s: datetime.fromisoformat(s)
    assert select_version(versions, at("2025-12-31T00:00:00+00:00")) is None
    assert select_version(versions, at("2026-02-15T00:00:00+00:00")).version == 1
    # Same effective date: the higher version wins.
    assert select_version(versions, at("2026-03-05T00:00:00+00:00")).version == 3
    # effective_from is midnight in the config's timezone (Asia/Kolkata, UTC+5:30).
    assert select_version(versions, datetime(2026, 2, 28, 18, 29, tzinfo=UTC)).version == 1
    assert select_version(versions, datetime(2026, 2, 28, 18, 30, tzinfo=UTC)).version == 3
    assert select_version(versions, at("2026-03-05T00:00:00+00:00"), pinned=2).version == 2
    assert select_version(versions, at("2026-03-05T00:00:00+00:00"), pinned=7) is None


def test_rollback_publishes_a_new_version():
    src = source((1, "2026-01-01", 1), (2, "2026-03-01", 2))
    versions = [resolve("ind", v, src) for v in (1, 2)]
    new_version, text = rollback_text(versions, to=1)
    assert new_version == 3
    src.add(parse_document("ind", text, version=3))
    v3 = resolve("ind", 3, src)
    assert v3.config.effective_from == date(2026, 3, 1)  # replaces the live version from its date
    changed = {c.path for c in resolved_diff(versions[0].resolved, v3.resolved)}
    assert changed == {"version", "effective_from"}  # same content as v1
    assert select_version([*versions, v3], datetime(2026, 4, 1, tzinfo=UTC)).version == 3
    _, text2 = rollback_text(versions, to=1, effective_from=date(2026, 5, 1))
    assert "effective_from: 2026-05-01" in text2
    with pytest.raises(ValueError, match="already the latest"):
        rollback_text(versions, to=2)
    with pytest.raises(ValueError, match="does not exist"):
        rollback_text(versions, to=9)
    with pytest.raises(ValueError, match="nothing to roll back"):
        rollback_text([], to=1)


def test_diff_text_and_resolved():
    src = source((1, "2026-01-01", 1), (2, "2026-03-01", 2))
    a, b = resolve("ind", 1, src), resolve("ind", 2, src)
    assert "-version: 1" in text_diff(a.text, b.text)
    changes = {c.path: c for c in resolved_diff(a.resolved, b.resolved)}
    assert changes["cost_drivers[tokens].rate"].old == 1.0
    assert changes["cost_drivers[tokens].rate"].new == 2.0
    assert changes["extends"].kind == "changed"
    added = resolved_diff({"a": 1}, {"a": 1, "b": {}})
    assert added[0].kind == "added"
    assert resolved_diff({"a": 1}, {})[0].kind == "removed"


def test_durations():
    assert parse_duration("45s") == 45
    assert parse_duration("30m") == 1800
    assert parse_duration("1h30m") == 5400
    assert parse_duration("2d") == 172800


def test_shipped_configs_are_valid():
    ok, errors = validate_all(load_dir(ROOT / "configs"))
    assert not errors, "\n".join(e.render() for e in errors)
    assert {rc.name for rc in ok} >= {"ecommerce", "chatbot"}


def test_load_dir_reports_bad_layout(tmp_path: Path):
    (tmp_path / "loose.yaml").write_text("version: 1\n")
    (tmp_path / "ind").mkdir()
    (tmp_path / "ind" / "latest.yaml").write_text("version: 1\n")
    with pytest.raises(ConfigError) as exc:
        load_dir(tmp_path)
    assert len(exc.value.problems) == 2
    with pytest.raises(ConfigError, match="does not exist"):
        load_dir(tmp_path / "missing")


def test_schema_export_is_current():
    exported = json.loads((ROOT / "schema" / "config.schema.json").read_text())
    assert exported == IndustryConfig.model_json_schema(), "run: make schema"


def test_dedent_helper_round_trip():
    assert config_from_yaml(textwrap.dedent(BASIC)).config.currency == "USD"


def test_judge_models_read_an_older_single_model_as_a_list():
    from pydantic import ValidationError

    from roi_engine.config.schema import JudgeConfig

    old = JudgeConfig.model_validate({"model": "vendor/a", "price_in": 0.1, "price_out": 0.5})
    assert old.models == ["vendor/a"] and old.batch_size == 10
    new = JudgeConfig.model_validate(
        {"models": ["vendor/a:free", "openrouter/free"], "price_in": 0, "price_out": 0}
    )
    assert new.models == ["vendor/a:free", "openrouter/free"]
    with pytest.raises(ValidationError, match="either model or models"):
        JudgeConfig.model_validate({"model": "a", "models": ["b"], "price_in": 0, "price_out": 0})
    with pytest.raises(ValidationError):
        JudgeConfig.model_validate({"models": [], "price_in": 0, "price_out": 0})


def test_the_text_industries_state_their_expected_wrong_share():
    from roi_engine import load_dir, resolve

    source = load_dir(ROOT / "configs")
    for name in ("chatbot", "ecommerce", "hospital_admin", "voice_agent"):
        ml = resolve(name, max(source.versions(name)), source).config.classification.ml
        assert ml.expected_wrong_share is not None and 0 < ml.expected_wrong_share < 0.2
        assert ml.judge is not None and all(
            m.endswith(":free") or m == "openrouter/free" for m in ml.judge.models
        )
        assert (ml.judge.price_in, ml.judge.price_out) == (0, 0)
