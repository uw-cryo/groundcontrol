"""Exact kernel weights and the weight floor, as pure-array functions.

The oracle is shapely: the area of the kernel polygon inside each pixel box, built
in the test from the kernel's ground corners. The ellipse is an inscribed n-gon,
so its tolerance is the n-gon's sagitta along the boundary within one pixel.
"""

import numpy as np
import pytest
import shapely

from groundcontrol.sample import (
    _floor_index,
    _floor_weights,
    _kernel_frame,
    _kernel_reach,
    _kernel_stats,
    _kernel_weights,
)

SIZES = [(10, 11), (20, 11), (40, 11), (11, 11), (0.3, 0.2), (300, 100)]
PIXELS = [0.5, 1, 3, 10, 30, 90]
N_GON = 16384


def _maps(p):
    """Pixel offsets (col, row) per ground meter (east, north): a north-up grid, a
    grid turned 1.3 degrees with scale 0.9996 (a UTM grid off its central
    meridian), and a pixel twice as tall as wide."""
    north_up = np.array([[1 / p, 0.0], [0.0, -1 / p]])
    t = np.radians(1.3)
    turned = np.array([[np.cos(t), -np.sin(t)], [-np.sin(t), -np.cos(t)]]) / (p * 0.9996)
    tall = np.array([[1 / p, 0.0], [0.0, -1 / (2 * p)]])
    return {"north_up": north_up, "turned": turned, "tall": tall}


def _ground_ring(shape, L, W, az):
    """Kernel boundary as ground offsets (east, north) from the point. A corner at
    bearing az + b and distance r lies at (r sin(az + b), r cos(az + b))."""
    a = np.radians(az)
    if shape == "rectangle":
        r = np.hypot(L, W) / 2
        b = np.arctan2(W, L)
        bearings = a + np.array([b, np.pi - b, np.pi + b, -b])
        return np.c_[r * np.sin(bearings), r * np.cos(bearings)]
    t = np.linspace(0, 2 * np.pi, N_GON, endpoint=False)
    along, across = np.cos(t) * L / 2, np.sin(t) * W / 2
    # across is 90 degrees clockwise of along
    return np.c_[along * np.sin(a) + across * np.sin(a + np.pi / 2),
                 along * np.cos(a) + across * np.cos(a + np.pi / 2)]


def _oracle(shape, L, W, az, G, du, dv, kc, kr):
    """shapely area of the kernel in each pixel of the window, in pixel units."""
    ring = _ground_ring(shape, L, W, az) @ G.T + [du, dv]
    poly = shapely.Polygon(ring)
    shapely.prepare(poly)
    c0 = np.arange(-kc, kc + 1, dtype=float)
    r0 = np.arange(-kr, kr + 1, dtype=float)
    C, R = np.meshgrid(c0, r0)
    boxes = shapely.box(C.ravel(), R.ravel(), C.ravel() + 1, R.ravel() + 1)
    hit = shapely.intersects(poly, boxes)
    full = shapely.contains(poly, boxes)
    area = np.where(full, 1.0, 0.0)
    edge = hit & ~full
    area[edge] = shapely.area(shapely.intersection(boxes[edge], poly))
    return area.reshape(C.shape)


def _cases():
    rng = np.random.default_rng(7)
    for L, W in SIZES:
        for p in PIXELS:
            for name, G in _maps(p).items():
                yield L, W, p, name, G, rng.uniform(0, 1, 2), rng.uniform(0, 360)


@pytest.mark.parametrize("shape", ["rectangle", "ellipse"])
def test_weights_against_shapely(shape):
    """Test 1, pure-array part. Every size of S on every pixel size of S, on three
    grid maps, at a random azimuth and position. Rectangle: 1e-8 of a pixel.
    Ellipse: the sagitta of the inscribed n-gon, (max(L, W) / 2) pi^2 / (2 n^2) in
    ground meters, times the largest pixels per meter of the map, times the pixel
    diagonal, as a fraction of the pixel area of 1."""
    worst, n_px = 0.0, 0
    for L, W, p, name, G, (du, dv), az in _cases():
        B = _kernel_frame(G[None], L, W, az)
        kc, kr = (int(k[0]) for k in _kernel_reach(B, shape))
        got = _kernel_weights(np.array([du]), np.array([dv]), B, shape, kc, kr)[0]
        want = _oracle(shape, L, W, az, G, du, dv, kc, kr)
        if shape == "rectangle":
            tol = 1e-8
        else:
            sagitta = (max(L, W) / 2) * np.pi ** 2 / (2 * N_GON ** 2)
            tol = sagitta * np.linalg.norm(G, 2) * np.sqrt(2) + 1e-12
        err = np.abs(got - want).max()
        assert err <= tol, (L, W, p, name, az, err, tol)
        # the window holds the whole kernel
        assert want.sum() == pytest.approx(
            (L * W if shape == "rectangle" else np.pi * L * W / 4) * abs(np.linalg.det(G)),
            rel=1e-6)
        worst, n_px = max(worst, err / tol), n_px + got.size
    assert n_px > 500_000


@pytest.mark.parametrize("shape", ["rectangle", "ellipse"])
def test_weights_sum_to_the_kernel_area(shape):
    """Test 2. The weights before the floor times the pixel area equal L W or
    pi L W / 4, relative 1e-12, for 20 random positions and azimuths per size and
    pixel. The floor removes at most 1e-6 of the largest weight per pixel."""
    rng = np.random.default_rng(11)
    for L, W in SIZES:
        for p in PIXELS:
            for G in _maps(p).values():
                n = 20
                du, dv = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
                az = rng.uniform(-720, 720, n)
                B = _kernel_frame(np.broadcast_to(G, (n, 2, 2)).copy(), L, W, az)
                kc, kr = (int(k.max()) for k in _kernel_reach(B, shape))
                step = max(1, 1_000_000 // ((2 * kc + 1) * (2 * kr + 1)))
                w = np.concatenate([
                    _kernel_weights(du[i:i + step], dv[i:i + step], B[i:i + step], shape, kc, kr)
                    for i in range(0, n, step)])
                px_area = 1 / abs(np.linalg.det(G))
                area = L * W if shape == "rectangle" else np.pi * L * W / 4
                np.testing.assert_allclose(w.sum(axis=(1, 2)) * px_area, area, rtol=1e-12)
                f = _floor_weights(w)
                lost = (w - f).sum(axis=(1, 2))
                assert (lost <= 1e-6 * w.max(axis=(1, 2)) * (f == 0).sum(axis=(1, 2))).all()


def _lattice_points(p, northing, n_pts, odd_cols, odd_rows):
    """Points on pixel corners (even kernel side) or pixel centers (odd side) of a
    grid with origin (500000, northing + 4000) and step p, computed as coordinates
    the way a caller holds them, then indexed with the package's geotransform rule."""
    rng = np.random.default_rng(int(northing) + int(1000 * p))
    x0, y0 = 500000.0, northing + 4000.0
    i = rng.integers(100, 3000, n_pts)
    j = rng.integers(100, 3000, n_pts)
    x = x0 + (i + (0.5 if odd_cols else 0.0)) * p
    y = y0 - (j + (0.5 if odd_rows else 0.0)) * p
    col, _ = _floor_index(x, p, x0, 10 ** 9)
    row, _ = _floor_index(y, -p, y0, 10 ** 9)
    return (x - x0) / p - col, (y - y0) / -p - row


@pytest.mark.parametrize("n_along,n_across,expected", [(40, 10, 400), (10, 11, 110)])
def test_lattice_kernels_count_their_pixels(n_along, n_across, expected):
    """Test 4, grid frame. A kernel of n_along x n_across pixels with its edges on
    pixel edges, at azimuths 0, 90, 180 and 270, pixels 0.1, 0.25, 1/3, 0.5, 1 and 3,
    northings 4.1e6 and 9.1e6, 12 points each: 576 kernels, each with exactly the
    expected count of pixels of positive weight after the floor. Every pixel just
    outside the kernel is invalid and the kernel is still full."""
    checked = 0
    for p in (0.1, 0.25, 1 / 3, 0.5, 1.0, 3.0):
        G = np.array([[1 / p, 0.0], [0.0, -1 / p]])
        for northing in (4.1e6, 9.1e6):
            for az in (0, 90, 180, 270):
                along_cols = az in (90, 270)
                cols = n_along if along_cols else n_across
                rows = n_across if along_cols else n_along
                du, dv = _lattice_points(p, northing, 12, cols % 2, rows % 2)
                n = len(du)
                B = _kernel_frame(np.broadcast_to(G, (n, 2, 2)).copy(), n_along * p,
                                  n_across * p, az)
                kc, kr = (int(k.max()) for k in _kernel_reach(B, "rectangle"))
                w = _floor_weights(_kernel_weights(du, dv, B, "rectangle", kc, kr))
                count = (w > 0).sum(axis=(1, 2))
                assert (count == expected).all(), (p, northing, az, count)
                # every pixel of weight 0 is nodata: the kernel is still full
                Z = np.where(w > 0, 1.0, np.nan).reshape(n, -1)
                vf = _kernel_stats(Z, w.reshape(n, -1), ("mean",), 1.0)["valid_fraction"]
                assert (vf == 1.0).all()
                checked += n
    assert checked == 576


def test_weight_zero_pixel_in_the_window_leaves_the_kernel_full():
    """An invalid pixel in the window's corner, outside a disc, does not count;
    the same pixel made to touch the disc makes the kernel partial."""
    G = np.array([[1.0, 0.0], [0.0, -1.0]])
    B = _kernel_frame(G[None], 9.0, 9.0, 0.0)
    w = _floor_weights(_kernel_weights(np.array([0.5]), np.array([0.5]), B, "ellipse", 5, 5))
    assert w[0, 0, 0] == 0.0 and w[0, 5, 5] == 1.0
    Z = np.ones(w.shape)
    Z[0, 0, 0] = np.nan
    assert _kernel_stats(Z.reshape(1, -1), w.reshape(1, -1), ("mean",), 1.0)[
        "valid_fraction"][0] == 1.0
    edge = np.argwhere((w[0] > 0) & (w[0] < 1))[0]
    Z[0, edge[0], edge[1]] = np.nan
    vf = _kernel_stats(Z.reshape(1, -1), w.reshape(1, -1), ("mean",), 1.0)["valid_fraction"][0]
    assert 0.0 < vf < 1.0


def test_tiny_kernels_keep_their_pixels():
    """A kernel 1e-8 of a pixel across keeps 1 to 4 pixels after the floor, never 0."""
    rng = np.random.default_rng(5)
    G = np.array([[1.0, 0.0], [0.0, -1.0]])
    n = 500
    du = np.r_[rng.uniform(0, 1, n - 4), 0.0, 0.5, 0.0, 1e-9]
    dv = np.r_[rng.uniform(0, 1, n - 4), 0.0, 0.0, 0.5, 1e-9]
    for shape in ("rectangle", "ellipse"):
        B = _kernel_frame(np.broadcast_to(G, (n, 2, 2)).copy(), 1e-8, 1.2e-8,
                          rng.uniform(0, 360, n))
        w = _floor_weights(_kernel_weights(du, dv, B, shape, 1, 1))
        count = (w > 0).sum(axis=(1, 2))
        assert count.min() >= 1 and count.max() <= 4


def test_reach_holds_the_kernel():
    """The window from _kernel_reach leaves the outer ring of pixels at weight 0
    after the floor, for every point position."""
    rng = np.random.default_rng(9)
    for shape in ("rectangle", "ellipse"):
        for p in (0.5, 3.0, 30.0):
            G = _maps(p)["turned"]
            n = 50
            B = _kernel_frame(np.broadcast_to(G, (n, 2, 2)).copy(), 40.0, 11.0,
                              rng.uniform(0, 360, n))
            kc, kr = (int(k.max()) for k in _kernel_reach(B, shape))
            w = _floor_weights(_kernel_weights(rng.uniform(0, 1, n), rng.uniform(0, 1, n), B,
                                               shape, kc + 1, kr + 1))
            ring = w.copy()
            ring[:, 1:-1, 1:-1] = 0
            assert ring.max() == 0.0


def test_unknown_shape_is_refused():
    with pytest.raises(ValueError, match="rectangle"):
        _kernel_weights(np.zeros(1), np.zeros(1), np.eye(2)[None], "disc", 1, 1)
