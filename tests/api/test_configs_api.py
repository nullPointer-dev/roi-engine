from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from roi_api.services.configs import seed_from_dir
from roi_engine.config import ConfigError
from tests.conftest import ROOT

NEW_INDUSTRY = """
version: 1
effective_from: 2026-01-01
extends: [_shared/llm_pricing@v7]
label: Lighthouse keeping
currency: EUR
fx: {USD: 0.92}
transaction_types: [lamp_check]
classification:
  rules: [{outcome: success, when: {field: lit, op: eq, value: true}}]
value_rules:
  - {outcome: success, value: 12}
"""


def by_industry(client: TestClient) -> dict:
    return {c["industry"]: c for c in client.get("/configs").json()}


def test_list_configs_reports_the_live_version(client: TestClient):
    configs = by_industry(client)
    assert {"ecommerce", "chatbot"} <= set(configs)
    assert not any(name.startswith("_") for name in configs)  # libraries are not industries
    eco = configs["ecommerce"]
    assert (eco["live_version"], eco["currency"], eco["locale"]) == (3, "USD", "en-US")
    assert "partial_success" in {o["label"] for o in eco["outcomes"] if o["custom"]}
    assert eco["counts"]["outcome_categories"] == 6
    assert configs["chatbot"]["labels"]["support_l1"] == "Support L1"


def test_versions_detail_and_diff(client: TestClient):
    versions = client.get("/configs/ecommerce/versions").json()
    assert [(v["version"], v["live"]) for v in versions] == [(3, True), (2, False), (1, False)]
    detail = client.get("/configs/ecommerce/2").json()
    assert detail["lineage"] == ["_shared/llm_pricing@v7", "_modalities/chat@v2", "ecommerce@v2"]
    assert detail["hash"] == versions[1]["hash"]
    diff = client.get("/configs/ecommerce/diff", params={"a": 1, "b": 2}).json()
    paths = {c["path"]: c for c in diff["changes"]}
    assert "-  - {id: loop, outcome: looped, value: -6}" in diff["text"]
    assert paths["cost_drivers[llm_input].rate"]["old"] == 0.25
    assert client.get("/configs/nowhere/versions").status_code == 404
    assert client.get("/configs/_shared/llm_pricing/versions").status_code == 404


def test_new_industry_from_yaml_draft_then_publish(client: TestClient):
    created = client.post(
        "/configs", json={"name": "lighthouse_keeping", "yaml": NEW_INDUSTRY, "author": "me"}
    )
    assert created.status_code == 201, created.text
    assert created.json()["status"] == "draft"
    listed = by_industry(client)["lighthouse_keeping"]
    assert (listed["published"], listed["has_draft"]) == (False, True)
    published = client.post(
        "/configs/lighthouse_keeping/publish", json={"version": 1, "change_note": "first"}
    )
    assert published.json()["status"] == "published"
    listed = by_industry(client)["lighthouse_keeping"]
    assert (listed["published"], listed["live_version"], listed["label"]) == (
        True,
        1,
        "Lighthouse keeping",
    )
    again = client.post("/configs/lighthouse_keeping/publish", json={"version": 1})
    assert again.status_code == 409
    assert (
        client.post("/configs/lighthouse_keeping/publish", json={"version": 9}).status_code == 404
    )


def test_bad_yaml_fails_with_readable_problems(client: TestClient):
    bad = client.post(
        "/configs",
        json={"name": "broken", "yaml": NEW_INDUSTRY.replace("currency: EUR", "currency: euro")},
    )
    assert bad.status_code == 422
    assert any(p.startswith("currency:") for p in bad.json()["problems"])
    old_version = client.post(
        "/configs",
        json={"name": "ecommerce", "yaml": NEW_INDUSTRY.replace("version: 1", "version: 3")},
    )
    assert old_version.status_code == 422
    assert "must be above v3" in old_version.json()["problems"][0]
    assert (
        client.post("/configs", json={"name": "Bad Name", "yaml": NEW_INDUSTRY}).status_code == 422
    )
    unpublished_parent = NEW_INDUSTRY.replace("llm_pricing@v7", "llm_pricing@v99")
    assert (
        client.post("/configs", json={"name": "lamps", "yaml": unpublished_parent}).status_code
        == 422
    )


def test_rollback_publishes_a_new_version(client: TestClient):
    response = client.post("/configs/ecommerce/rollback", params={"to": 1}, json={"author": "me"})
    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["version"], body["status"], body["rolled_back_from"]) == (4, "published", 1)
    assert by_industry(client)["ecommerce"]["live_version"] == 4
    changes = client.get("/configs/ecommerce/diff", params={"a": 1, "b": 4}).json()["changes"]
    assert {c["path"] for c in changes} == {"version", "effective_from"}
    assert client.post("/configs/ecommerce/rollback", params={"to": 4}).status_code == 409


def test_seeding_is_idempotent(db: Session):
    assert seed_from_dir(db, ROOT / "configs") == []


def test_a_published_version_never_changes(db: Session, tmp_path: Path):
    configs = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", configs)
    path = configs / "chatbot" / "v3.yaml"
    path.write_text(path.read_text().replace("value: -90}", "value: -95}"))
    with pytest.raises(ConfigError) as err:
        seed_from_dir(db, configs)
    problems = err.value.problems
    assert problems[0] == "published versions never change"
    assert any(p.startswith("chatbot@v3:") and "new version" in p for p in problems)
