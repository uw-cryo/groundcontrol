# Sampling a raster at points: the definitions

`groundcontrol.sample` is the one place where a raster is read at point locations. This page
states what each mode computes, so that a number can be compared with another package's
without reading the code. Every mode reads the source file at native resolution: no overview
level, no decimated read, no resampling.

## What is common to all modes

- **Geometry.** Pixel `(row, col)` covers `x0 + col * a` to `x0 + (col + 1) * a` in `x`. The
  pixel covers the same range in `y` with the signed row step `e`, which is negative for a
  north-up raster. This is GDAL's geotransform. The pixel center is at `col + 0.5`,
  `row + 0.5`. A point is inside the raster when `floor((x - x0) / a)`, `floor((y - y0) / e)`
  is a valid index. The west and north edges of a north-up raster are therefore inside, and
  the east and south edges are outside.
- **Pixel-as-area or pixel-as-point files.** The `AREA_OR_POINT` tag is not read. GDAL already
  returns a geotransform in which the value of a `Point` file sits at the pixel center, and
  that geotransform is what is used. A caller that sets `GTIFF_POINT_GEO_IGNORE=TRUE` shifts
  every sample by half a pixel, and this package cannot see the setting.
- **Nodata.** The file's nodata value, NaN and infinities are missing data.
- **Frames.** The points must be in the raster's CRS; a GeoDataFrame's CRS or the `points_crs`
  argument is checked, never assumed. A declared vertical conflict is refused.
- **Outside.** A point outside the raster, or with a non-finite coordinate, gets NaN.
- **Rotated geotransforms** are refused. North-up and south-up rasters are both read.
- **In-memory arrays.** An array with no source file is the same raster as its file when it
  still carries the file's geotransform, which rioxarray keeps through arithmetic. Pixel
  edges are then the file's to the last bit. An array without a geotransform that matches its
  coordinates has its grid rebuilt from its first and last pixel centers. Rebuilt edges are
  good to rounding only. On a pixel size that is not exactly representable, such as 0.3 m, a
  point exactly on a pixel edge can then fall on either side of the edge.
- **Boundaries.** A radius and the bounds of a footprint are closed. The bounds carry a
  slack of 1e-9 of the size of the radius or footprint. A pixel center exactly on the
  boundary is then inside wherever the coordinates resolve that slack. Where the pixel is
  small against the coordinate, such as a 0.05 m pixel at a UTM northing of 4,100,000 m,
  the rounding of the coordinates is larger than the slack. A center exactly on the boundary
  can then fall on either side, and radius mode and a circular footprint can differ there.

## Point modes: `sample_raster`, `sample_points`

`sample_raster` takes and returns a GeoDataFrame; `sample_points` takes coordinate arrays and
returns a dict of arrays. They run the same code.

| Mode | Evaluated at | What it returns | Nodata | Raster edge |
|---|---|---|---|---|
| `method="nearest"` | the pixel that contains the point | that pixel's value | NaN if that pixel is nodata | every point inside the raster has a pixel |
| `method="linear"` (default) | the point's own position | bilinear between the four surrounding pixel centers | NaN if any of the four is nodata, also one with zero weight | NaN in the outer half-pixel rim, where there are not four centers |
| `radius=R` | the point's own position | median, NMAD, count and mean of the pixels whose centers are within `R` (closed; `R` in CRS units, not rounded to pixels) | left out, not counted | clipped to the raster; NaN and count 0 when no center is in range |

For `nearest`, a point exactly on a pixel edge belongs to the pixel that the index rule above
names. That pixel is the one east of a vertical edge. For a horizontal edge the pixel is the
one south of the edge in a north-up raster and the one north of the edge in a south-up
raster. The answer does not depend on the other points in the call.

## Footprints: `sample_footprint`

Statistics over a rectangle or a circle centered on the point's own position.

- **Membership.** A pixel belongs to the footprint when its center is inside or on the
  boundary. Each such pixel counts once. Coverage of the pixel's area by the footprint is not
  used as a weight.
- **Rectangle.** `length` along `azimuth`, `width` across. **Circle.** `radius`.
- **Frame.** `frame="true"` is the default. Lengths are then meters on the ground and the
  azimuth is from true north. Each pixel-center offset is mapped to true east and north with
  the grid's local map at the point, `crs.grid_jacobian`. That one step accounts for the scale
  factor, the meridian convergence and a non-conformal grid. With `frame="grid"` lengths are
  CRS units and the azimuth is from grid north. The result records which frame was used.
- **Returned.** Mean, median, NMAD; `n` valid pixels; `n_nominal` pixel centers in the
  footprint whether valid or not, beyond the raster's edge included; `fraction = n / n_nominal`.
- **Nodata and edges.** Nodata pixels are left out and lower `fraction`. A footprint crossing
  the raster's edge is clipped, and `fraction` shows it.
- **Where the mean belongs.** The mean is an average over pixel centers. The centroid of
  those centers is up to half a pixel from the point, and farther when pixels are missing.
  `off_x` and `off_y` give that offset. On sloping ground the mean differs from the height at
  the point by the gradient times the offset. Pass `gradient=(dzdx, dzdy)` to get
  `mean_recentered`, which is the mean moved to the point along a plane with that gradient.
  The plain `mean` is never altered.
- **No defaults.** Length, width, azimuth and radius describe the measurement being compared,
  such as a segment length, a beam width and a track direction. They are arguments. The
  caller derives the azimuth from a ground track.

## Gradients, slope and aspect: `sample_gradient`, `window_gradient`

- **Window.** `(2k+1) x (2k+1)` pixels centered on the pixel that contains the point, with
  `k` given, or `k = max(1, round(length / pixel / 2))` from a length. The length scale is
  part of the definition: a slope over 3 pixels and a slope over 41 are different quantities.
- **Fit.** The gradient is that of a plane fitted by weighted least squares with the weights
  of Horn (1981): 2 on the center row and column, 1 elsewhere and 0 at the center. On a
  window with every pixel valid the fit equals the Horn formula. At `k = 1` the fit is the
  3 x 3 slope that `gdaldem` computes.
- **Nodata and edges.** Missing pixels are left out, and the three parameters of the plane
  are solved together. The result stays exact on a plane. The shortcut of evaluating the two
  Horn sums over the remaining pixels is not used. Once pixels are missing on one side, the
  mean height of the surface no longer cancels out of those sums, and the error grows with
  absolute elevation. On a 1500 m surface in the tests of this package the shortcut is more
  than 15 degrees off. `count` reports the pixels used. Keep `count == (2k+1)**2` to use full
  windows only.
- **Returned.** `dzdx`, `dzdy` along the grid axes, with `slope_grid` and `aspect_grid`; and,
  on the ground, `dzde`, `dzdn`, `slope_true` and `aspect_true`. Aspect is the downhill
  direction in degrees clockwise from north, as `gdaldem aspect` reports it. Aspect is NaN on
  flat ground. `gdaldem` measures from grid north, so its number is `aspect_grid`. The two
  aspects differ by the meridian convergence, and the two slopes differ by the scale factor.
- **`window_gradient`** is the same fit on arrays of windows, for a caller that holds the
  pixels already.

## Agreement with other implementations

The tests compare these functions with numbers from a private pipeline's sampler on a
synthetic surface, at 300 points on a 1 m raster and 300 points on a 3 m raster. The two sets
of rules agree in three cases, and there the results are identical to the last bit:

- the value of the containing pixel;
- the slope on a window with every pixel valid;
- a grid-frame rectangle mean that fits inside the slope window, moved to the point along the
  gradient of the window.

This package differs from that sampler in three stated ways. It fits a plane where a window
has missing pixels. It counts rectangle pixels that reach beyond the slope window. It returns
a footprint mean without requiring the slope window to be complete.
