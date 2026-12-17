"""A made-up industry runs end to end through the API, with no restart and no code:
created from YAML in a temp folder, published, fed a CSV, scored, summarised."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

YAML = """
version: 1
effective_from: 2026-01-01
extends: [_shared/llm_pricing@v7]
label: Beekeeping
currency: EUR
locale: de-DE
timezone: Europe/Berlin
fx: {USD: 0.92}
signals:
  merge: {hive_state: last}
lifecycle:
  terminal_when: {field: hive_state, op: in, value: [harvested, lost]}
transaction_types: [hive_inspection]
channels: [field]
outcomes:
  custom_labels: {swarmed: no_answer}
classification:
  rules:
    - {id: lost, outcome: swarmed, when: {field: hive_state, op: eq, value: lost}}
    - {id: harvested, outcome: success, when: {field: hive_state, op: eq, value: harvested}}
cost_drivers:
  - {name: keeper_time, label: Keeper time, category: labour, type: per_unit, signal: minutes, rate: 0.5, owner_team: keepers}
value_rules:
  - {type: hive_inspection, outcome: success, value: "honey_kg * 8"}
  - {outcome: swarmed, value: -40}
"""

CSV = """event_id,transaction_id,industry,transaction_type,channel,timestamp,hive_state,minutes,honey_kg
h1,hive-1,beekeeping,hive_inspection,field,2026-11-03T08:00:00+00:00,harvested,30,5
h2,hive-2,beekeeping,hive_inspection,field,2026-11-04T08:00:00+00:00,lost,20,
"""


def test_a_made_up_industry_runs_end_to_end_through_the_api(client: TestClient, tmp_path: Path):
    folder = tmp_path / "configs" / "beekeeping"
    folder.mkdir(parents=True)
    (folder / "v1.yaml").write_text(YAML)
    created = client.post(
        "/configs", json={"name": "beekeeping", "yaml": (folder / "v1.yaml").read_text()}
    )
    assert created.status_code == 201, created.text
    assert client.post("/configs/beekeeping/publish", json={"version": 1}).status_code == 200
    listed = {c["industry"]: c for c in client.get("/configs").json()}
    assert listed["beekeeping"]["currency"] == "EUR"  # in the industry select, no restart

    upload = client.post(
        "/transactions/upload", files={"file": ("hives.csv", CSV.encode(), "text/csv")}
    ).json()
    assert (upload["accepted"], upload["rejected"]) == (2, [])

    summary = client.get("/roi/summary", params={"industry": "beekeeping"}).json()
    total = summary["total"]
    assert (summary["currency"], total["count"], total["successes"]) == ("EUR", 2, 1)
    assert total["cost"] == 25.0 and total["value"] == 0.0  # 5 kg x 8, less a swarm at 40
    assert total["net"] == -25.0
    receipt = client.get("/transactions/hive-2").json()
    assert (receipt["outcome"], receipt["custom_label"], receipt["outcome_value"]) == (
        "no_answer",
        "swarmed",
        -40,
    )
    teams = client.get("/roi/teams", params={"industry": "beekeeping"}).json()
    keepers = next(r for r in teams["rows"] if r["team"] == "keepers")
    assert keepers["totals"]["cost"] == 25.0  # the owner team carries the cost
    assert teams["total"]["net"] == total["net"]
    swarms = client.get(
        "/transactions", params={"industry": "beekeeping", "custom_label": "swarmed"}
    )
    assert swarms.json()["total"] == 1
