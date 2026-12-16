import json

import pytest

from cvkit import registry


def test_all_18_registered_once():
    ps = registry.all_projects()
    assert [p.id for p in ps] == list(range(1, 19))


def test_tiers_and_milestones_cover_the_catalog():
    ps = registry.all_projects()
    assert {p.tier for p in ps} == {1, 2, 3}
    assert [p.id for p in ps if p.tier == 1] == [1, 2, 3, 4, 5, 6]
    assert [p.id for p in ps if p.tier == 2] == [7, 8, 9, 10, 11, 12]
    assert [p.id for p in ps if p.tier == 3] == [13, 14, 15, 16, 17, 18]
    assert {p.milestone for p in ps} == set(registry.MILESTONES)


def test_every_project_declares_pipeline_and_stretch():
    for p in registry.all_projects():
        assert p.pipeline and p.stretch and p.problem, p.id


def test_schemas_are_valid_json_schema_objects():
    for p in registry.all_projects():
        s = p.json_schema()
        assert s["type"] == "object"
        json.dumps(s)
