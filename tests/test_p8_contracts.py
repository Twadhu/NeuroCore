from __future__ import annotations

import json
from pathlib import Path


def test_p8_integration_schemas_are_valid_json_with_versioned_boundaries() -> None:
    root = Path(__file__).parents[1] / "contracts"
    observation = json.loads((root / "machinepulse-p8-observation-v1.schema.json").read_text())
    diagnostic = json.loads((root / "machinepulse-p8-diagnostic-v1.schema.json").read_text())
    assert observation["properties"]["schema"]["const"] == "machinepulse.neurocore-p8-observation"
    assert observation["properties"]["version"]["const"] == 1
    assert diagnostic["properties"]["version"]["const"] == 1
    assert diagnostic["properties"]["control_authority"]["const"] == "none_advisory_only"
    assert diagnostic["properties"]["energy"]["const"] == "not_measured"
    for name in ("physical_predicted", "auxiliary_predicted", "learning_authorized", "resources"):
        assert name in diagnostic["required"]
