"""The CI workflow must parse: a broken file fails on GitHub before any job runs, so
nothing else would catch it locally."""

from __future__ import annotations

import yaml

from tests.conftest import ROOT


def test_ci_workflow_parses_and_every_job_has_steps():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    jobs = workflow["jobs"]
    assert set(jobs) == {"backend", "frontend", "postgres", "docker"}
    for name, job in jobs.items():
        assert job["runs-on"] == "ubuntu-latest", name
        assert job["steps"] and all("uses" in s or "run" in s for s in job["steps"]), name
    assert set(jobs["postgres"]["services"]) == {"postgres"}
    assert jobs["postgres"]["services"]["postgres"]["image"].startswith("postgres:")
