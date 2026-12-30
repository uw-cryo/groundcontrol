"""Step evidence that cannot be read, and the provenance of a step crossed on a plate model."""
import json

import geopandas as gpd
import numpy as np
import pytest

from groundcontrol.crs import propagate_epoch


def _row(raw, vel):
    return gpd.GeoDataFrame(
        {"id": ["ST00"], "height": [1400.0], "coord_epoch": [2011.0], "vel_e": [vel],
         "vel_n": [vel], "vel_u": [vel], "raw": [raw], "transform_id": ["x"]},
        geometry=gpd.points_from_xy([85.2], [28.1]), crs="EPSG:7912")


def test_malformed_step_evidence_raises():
    """A ``raw`` text that names eq_steps and is not JSON is corrupt, not unchecked."""
    with pytest.raises(ValueError, match="ST00.*corrupt step evidence"):
        propagate_epoch(_row('{"eq_steps": [2015.31', 0.01), target_epoch=2022.27)


@pytest.mark.parametrize("raw", [
    '[{"eq_steps": [2015.31]}]',
    json.dumps(json.dumps({"eq_steps": [2015.31]})),
    '{"props": {"eq_steps": [2015.31]}}',
    json.dumps({"props": json.dumps({"eq_steps": [2015.31]})}),
    '{"eq_steps": [[2015.31]]}',
    '{"eq_steps": {"2015.31": "M7.8"}}',
    '{"eq_steps": [], "eq_steps_through": [2020.5]}',
    [{"eq_steps": [2015.31]}],
    {"props": {"eq_steps": [2015.31]}},
], ids=["list", "encoded-twice", "nested", "nested-text", "list-of-lists", "steps-object",
        "through-list", "python-list", "python-nested"])
def test_step_evidence_of_the_wrong_shape_raises(raw):
    """Evidence that parses and is not one object with a list of numbers is corrupt."""
    with pytest.raises(ValueError, match="ST00"):
        propagate_epoch(_row(raw, 0.01), target_epoch=2022.27)


@pytest.mark.parametrize("raw", [
    None, np.nan, "", "free text", '{"sta": "ST00"}', "[1, 2]", '{"eq_steps": null}',
    '{"eq_steps_through": 2020.5}', '{"note": "eq_steps not looked up"}', {"sta": "ST00"},
], ids=["none", "nan", "empty", "text", "other-key", "other-list", "null", "through-alone",
        "note", "python-other-key"])
def test_a_row_without_step_evidence_is_moved_and_counted(raw):
    """No evidence is not corrupt evidence: the row moves and is reported as unchecked."""
    out = propagate_epoch(_row(raw, 0.01), target_epoch=2022.27)
    assert out["coord_epoch"].iloc[0] == 2022.27
    assert out.attrs["epoch_propagation"]["n_step_unchecked"] == 1


def test_step_evidence_as_bytes_is_read():
    """JSON bytes hold the same evidence as the text: the crossed step stops the row."""
    with pytest.warns(UserWarning):
        out = propagate_epoch(_row(b'{"eq_steps": [2015.31]}', 0.01), target_epoch=2022.27)
    assert out["coord_epoch"].iloc[0] == 2011.0
