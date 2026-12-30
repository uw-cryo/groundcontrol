"""Step evidence that cannot be read, and the provenance of a step crossed on a plate model."""
import geopandas as gpd
import numpy as np
import pytest

from groundcontrol.crs import ITRF2020PMM, propagate_epoch


def _row(raw, vel):
    return gpd.GeoDataFrame(
        {"id": ["ST00"], "height": [1400.0], "coord_epoch": [2011.0], "vel_e": [vel],
         "vel_n": [vel], "vel_u": [vel], "raw": [raw], "transform_id": ["x"]},
        geometry=gpd.points_from_xy([85.2], [28.1]), crs="EPSG:7912")


def test_malformed_step_evidence_raises():
    """A ``raw`` text that names eq_steps and is not JSON is corrupt, not unchecked."""
    with pytest.raises(ValueError, match="ST00.*corrupt step evidence"):
        propagate_epoch(_row('{"eq_steps": [2015.31', 0.01), target_epoch=2022.27)
