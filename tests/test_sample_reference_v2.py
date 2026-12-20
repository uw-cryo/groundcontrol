"""Test 32: the reference fixture for consumers, tests/data/sampler_reference_v2.npz.

The sizes in the fixture are examples, not recommendations. The values were frozen
by tests/make_sampler_reference_v2.py after the sampler passed its tests against
independent oracles, so a change here is a change in the sampler's numbers.
Integers and nearest values are exact; other floats match to 1e-12 relative, the
room left for another platform's floating point.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import make_sampler_reference_v2 as ref  # noqa: E402

REF = np.load(os.path.join(os.path.dirname(__file__), "data", "sampler_reference_v2.npz"))


@pytest.mark.parametrize("px", ref.PIXELS)
def test_reference_v2(tmp_path, px):
    got = ref.compute(px, str(tmp_path))
    tag = f"{px:g}m_"
    keys = [k for k in REF.files if k.startswith(tag)]
    assert sorted(keys) == sorted(got) and len(keys) == 50
    exact = 0
    for key in keys:
        want, have = REF[key], got[key]
        if want.dtype.kind == "i" or key.endswith(("points_nearest", "_x", "_y", "azimuth")):
            np.testing.assert_array_equal(have, want, err_msg=key)
        else:
            np.testing.assert_allclose(have, want, rtol=1e-12, atol=1e-12, err_msg=key)
        exact += int(np.array_equal(have, want, equal_nan=True))
    print(f"{px:g} m: {exact} of {len(keys)} arrays bit-equal")
