# Sampling a raster at points: the definitions

`groundcontrol.sample` is the one place where a raster is read at point locations. This page
states what each function computes, so that a number can be compared with another package's
without reading the code. Every function reads the source at native resolution. No overview
level, decimated read or resampling is used.

Four functions read a raster:

- `sample_points` and `sample_raster` return the value at each point, by nearest pixel or by
  bilinear interpolation. `sample_raster` takes and returns a GeoDataFrame; `sample_points`
  takes coordinate arrays and returns a dict of arrays. They run the same code.
- `sample_kernel` returns weighted statistics over a rectangle or an ellipse of stated size
  around each point. The radius mode of `sample_raster` is a disc of `sample_kernel`.
- `sample_gradient` returns the terrain gradient, slope and aspect over a window of stated
  size around each point.

The coordinate reference system is abbreviated CRS below. NMAD is the normalized median
absolute deviation, 1.4826 times the median absolute deviation. The script
`tests/make_sampling_docs_tables.py` prints every table of numbers on this page from the
synthetic rasters it builds.

## What is common to all functions

- **Geometry.** Pixel `(row, col)` covers `x0 + col * a` to `x0 + (col + 1) * a` in `x`. The
  pixel covers the same range in `y` with the signed row step `e`, which is negative for a
  north-up raster. This is GDAL's geotransform. The pixel center is at `col + 0.5`,
  `row + 0.5`. A point is inside the raster when `floor((x - x0) / a)`, `floor((y - y0) / e)`
  is a valid index. The west and north edges of a north-up raster are therefore inside, and
  the east and south edges are outside. North-up, south-up and west-left rasters are all
  read. Rotated geotransforms are refused.
- **Inputs.** The raster is one of these, with a single band:
  - A path. It is opened and closed inside the call.
  - An open rasterio dataset. It is used as the caller opened it and is left open, so one
    handle serves many calls. Its CRS and origin are then the caller's responsibility. A
    dataset opened at an overview level and a `WarpedVRT` are refused.
  - An xarray DataArray whose values are in memory. It is sampled from those values,
    with its own coordinates, CRS and nodata, and is never copied whole. Its x coordinates
    must be evenly spaced, and so must its y coordinates, with at least two along each axis.
    An array with uneven or single coordinates raises `ValueError`. Coordinates stored as
    float32 pass when they depart from a regular grid only by their own rounding.
  - A lazy DataArray, with or without dask, is read from its source file only when the
    sampler can prove that it is the array `rioxarray.open_rasterio` returned for that file.
    A dask array from `xarray.open_dataset` with the rasterio engine is accepted the same way.
    The array may have its one band selected, a new name, new attributes or a new nodata.
    Any other operation after the open that leaves the array lazy makes the proof fail.
    Examples are a dask computation, a shift, a roll, a reindexing, a rechunk and a persist.
    The file must also have one band, and the array must hold the file's pixel
    centers and the file's CRS. Any other lazy array raises `ValueError`. The remedies are
    to pass the path, or to call `.compute()` or `.load()` first. The proof reads private
    structures of xarray, rioxarray and dask. When those change, lazy arrays raise until the
    sampler is updated.
- **Scale and offset.** A file band with a scale other than 1 or an offset other than 0
  raises `ValueError`, whether it is given as a path, an open dataset or a lazy DataArray.
  The file stores raw values, not heights, and the sampler reads files without rescaling.
  An in-memory DataArray raises when its attributes carry such a `scale_factor` or
  `add_offset`, because it then holds raw values. An array opened with
  `mask_and_scale=True` and loaded keeps the two in its encoding, holds heights, and is
  sampled. That array is the remedy for a scaled file:
  `rioxarray.open_rasterio(path, mask_and_scale=True).load()`.
- **Pixel-as-area and pixel-as-point files.** The `AREA_OR_POINT` tag is not read. GDAL
  returns a geotransform in which the value of a `Point` file sits at the pixel center, and
  that geotransform is used. A path is opened with `GTIFF_POINT_GEO_IGNORE` off whatever the
  caller's setting. A dataset the caller opened with that option on is shifted by half a
  pixel, and the sampler cannot see that.
- **Sidecar files.** GDAL's persistent auxiliary metadata files, `.aux.xml`, can override a
  file's CRS, geotransform and nodata. The sampler reads them for its own opens of a path,
  whatever the caller's `GDAL_PAM_ENABLED`. A local sidecar beside a path is logged once per
  call. The sampler writes no sidecar. On a remote path, GDAL's documented behavior is to look
  for the sidecar, which can add one request per file unless the caller sets
  `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`.
- **Missing data.** A pixel is missing when it is the nodata value, is not finite, is masked
  by the file's per-dataset mask band, or is a DataArray's own nodata. For a file with
  floating-point heights, a pixel that GDAL's mask calls nodata is missing too. GDAL matches
  the nodata value within a tolerance. That catches a Float32 file tagged `-3.40282e+38`
  whose voids hold the exact Float32 minimum. A DataArray loaded into memory without
  `masked=True` has no GDAL mask, so it is tested by equality only. A pixel beyond the
  raster's edge is missing too. All-negative heights are ordinary values.
- **Frames.** The points must be in the raster's CRS. A GeoDataFrame's CRS or the
  `points_crs` argument is checked against it and never assumed. A declared vertical conflict
  is refused. When the raster reports no CRS, `declared_crs` is taken as its CRS, and that is
  logged. The sampler transforms no coordinates. The caller brings the points into the
  raster's frame and epoch with `groundcontrol.crs`, because rasterio cannot read a
  coordinate epoch today.
- **Outside.** A point outside the raster, or with a non-finite coordinate, gets NaN. Kernel
  and gradient results then report a count of 0.

## Point values: `sample_points`, `sample_raster`

| Mode | Evaluated at | What it returns | Missing data | Raster edge |
|---|---|---|---|---|
| `method="nearest"` | the pixel that contains the point | that pixel's value | NaN if that pixel is missing | every point inside the raster has a pixel |
| `method="linear"`, the default | the point's own position | bilinear between the four surrounding pixel centers | NaN if any of the four is missing, also one with zero weight | NaN in the outer half-pixel rim, where there are not four centers |

For `nearest`, a point exactly on a pixel edge belongs to the pixel that the index rule above
names. That pixel is the one east of a vertical edge. For a horizontal edge the pixel is the
one south of the edge in a north-up raster and the one north of the edge in a south-up
raster. The answer does not depend on the other points in the call.

`nearest` returns the stored value of the containing pixel as float64, exact for integers up
to 2^53. It never interpolates, and no vertical or unit conversion is applied to a value.
Missing data and points off the raster both return NaN. A caller that must tell them apart
reads the dataset's nodata value and tests the raster bounds.

`workers=` sets the number of threads that read and interpolate the point values. The default
is 1. The values do not depend on `workers`. Each thread opens the file itself, so `workers`
applies when the raster is given as a path, a lazy DataArray or an in-memory array. An open
rasterio dataset is one handle and is read on one thread. A call made inside the caller's own
`rasterio.Env` is also read on one thread, because the options and credentials of that
environment do not reach other threads. Radius mode, `sample_kernel` and `sample_gradient`
read on one thread. Each thread holds its own window, so peak memory grows with `workers`.
The sampler does not choose `workers` for you: keep `workers` times GDAL's own threads within
the cores that are free.

Class and mask rasters need `method="nearest"`, never the default. Bilinear interpolation
between classes 10 and 20 returns 15.

## Kernels: `sample_kernel`

`sample_kernel` returns statistics of the pixels under a rectangle or an ellipse centered on
each point.

- **Shape.** `shape="rectangle"` is `length` by `width`. `shape="ellipse"` has full axes
  `length` and `width`. A disc is an ellipse with `length == width`. `length` lies along
  `azimuth`. The azimuth is required except for a disc, and it is reduced modulo 180 degrees.
  `length`, `width` and `azimuth` are scalars or one value per point. They must be valid at
  every point with finite coordinates, and they are not read at the other points.
- **Frame.** With `frame="true"`, the default, lengths are meters on the ground and the
  azimuth is clockwise from true north. The kernel is mapped into the grid at each point by
  `crs.grid_jacobian` on a projected raster and by `crs.geographic_jacobian` on a degree
  raster, so meter, foot and degree rasters take the same ground kernel. This needs the
  raster's CRS. With `frame="grid"`, lengths are CRS units and the azimuth is clockwise from
  grid +y. `frame="grid"` is refused on a geographic raster.
- **Weights.** Each pixel's weight is the exact fraction of its area inside the kernel. The
  kernel never grows to reach a pixel center. A kernel smaller than a pixel therefore takes
  the 1 to 4 pixels it overlaps, with their area weights.
- **Weight floor.** A weight under 1e-6 of the kernel's largest weight is set to 0. The floor
  removes floating-point slivers where kernel edges fall on pixel edges. A pixel with weight 0
  does not count anywhere.
- **Count and valid fraction.** `count` is the number of valid pixels with positive weight. A
  kernel is full when no pixel with positive weight is missing. `valid_fraction` is exactly
  1.0 for a full kernel. Otherwise it is the weight of the valid pixels over the weight of all
  pixels, capped below 1, and 0.0 when no pixel is valid. The full test counts pixels, so a
  full kernel is never lost to floating-point sums.
- **Statistics.** `stats` names any of `"mean"`, `"median"`, `"stdev"`, `"nmad"`, `"min"` and
  `"max"`. With weights `w` and total weight `W` over the valid pixels:
  - `mean` is `sum(w z) / W`.
  - `stdev` is `sqrt(sum(w (z - mean)^2) / W)`, the population form.
  - `median` sorts the values and takes the cumulative weight `c`. `lo` is the first value
    with `c >= W/2 - t`, `hi` the first with `c > W/2 + t`, and `t = 1e-9 W`. The median is
    `(lo + hi) / 2`. A pixel with a sliver of weight cannot pull the median toward itself.
  - `nmad` is 1.4826 times the weighted median of `|z - median|`.
  - `min` and `max` are unweighted over the valid pixels with positive weight.
  - `stdev` and `nmad` are 0 for a kernel of one pixel, which then reports no roughness.
  - The name `"pNN"` is reserved for a percentile by the median's rule with `q W` in place of
    `W / 2`. Unknown names raise `ValueError`.
- **Minimum valid fraction.** Statistics are returned where `count >= 1` and
  `valid_fraction >= min_valid_fraction`, and are NaN elsewhere. The default 1.0 returns full
  kernels only. A full kernel cannot be displaced by missing data.
- **Offsets.** `off_x` and `off_y` are the weighted mean of the valid pixel centers minus the
  point, along grid +x and +y in CRS units. They pair with `dzdx` and `dzdy` from
  `sample_gradient`: `mean - dzdx * off_x - dzdy * off_y` corrects a mean to the point on a
  plane. They do not pair with `dzde` and `dzdn`. The sampler never applies them.

`count`, `valid_fraction`, `off_x` and `off_y` are returned for every point, also where the
statistics are NaN, so a caller can report what a minimum valid fraction drops.

## Radius mode of `sample_raster`

`sample_raster(radius=R)` and `groundcontrol-assess --radius R` call `sample_kernel` with a
disc of diameter `2 R` in meters on the ground, `frame="true"`, statistics median, NMAD and
mean, and `min_valid_fraction=0.0`. The columns are:

| Column | Meaning |
|---|---|
| `<name>` | area-weighted median; `diff` uses it |
| `<name>_nmad` | weighted NMAD |
| `<name>_n` | valid pixels with nonzero weight |
| `<name>_mean` | area-weighted mean |
| `<name>_valid_fraction` | share of the disc's weight on valid pixels, exactly 1.0 when none is missing |

The median and the NMAD need tens of pixels. Over a few pixels the median is one pixel's
value, and it jumps as the point moves. `sample_raster` raises a `UserWarning` once per call
when the median `<name>_n` over the valid points is under 10. On synthetic terrain with 500
points per case, the median equals the containing pixel's value at these counts of points:

| Pixel | Radius | Median `<name>_n` | Median equals `method="nearest"` |
|---|---|---|---|
| 0.5 m | 3.5 m | 183 | 11 of 500 |
| 1 m | 5 m | 100 | 17 of 500 |
| 3 m | 3.5 m | 10 | 192 of 500 |
| 4 m | 3.5 m | 7 | 296 of 500 |
| 10 m | 5 m | 4 | 431 of 500 |
| 30 m | 5 m | 2 | 494 of 500 |

On pixels near the radius or larger, use `method="linear"` or a larger radius. The mean is the
right comparison for a height that is itself an average over a footprint.

## Changes from version 0.5

Version 0.5 had `sample_raster` only. `sample_points`, `sample_kernel` and `sample_gradient`
are new. This section lists what `sample_raster` and `groundcontrol-assess` now do
differently.

### Radius mode

In version 0.5 and earlier, radius mode took every pixel whose center lay within `R`, with
`R` in raster CRS units. `R` was therefore feet on a foot grid and degrees on a degree grid.
A radius under half the pixel diagonal could find no center and returned NaN. Radius mode now
weights each pixel by its area inside a disc of radius `R` meters on the ground. The same
synthetic terrain and points give these changes of the median column:

| Pixel | Radius | NMAD of the change | Largest change | NaN that became a value |
|---|---|---|---|---|
| 0.5 m | 3.5 m | 0.003 m | 0.045 m | 0 of 500 |
| 1 m | 5 m | 0.005 m | 0.101 m | 0 of 500 |
| 3 m | 3.5 m | 0.060 m | 0.462 m | 0 of 500 |
| 4 m | 3.5 m | 0.116 m | 0.933 m | 0 of 500 |
| 10 m | 5 m | 0.000 m | 1.550 m | 96 of 500 |
| 30 m | 5 m | 0.000 m | 0.000 m | 455 of 500 |

The synthetic terrain has relief at wavelengths from 2 to 400 m and is likely rougher at
fine scales than a lidar terrain model.

- `<name>_n` now counts the partial ring of pixels at the disc's edge.
- `<name>_mean` and `<name>_valid_fraction` are new columns.
- A raster with no CRS now raises in radius mode when `check_crs=False` is given.
- On an in-memory array, a point outside the raster now gets NaN. Version 0.5 took the
  pixels within `R` of it.

### Point modes

- On a raster path, `method="linear"` returns the same numbers as version 0.5. A comparison
  of 20,000 points on rasters of 0.5, 1, 3 and 30 m pixels found them equal bit for bit. On a
  raster whose pixel size is not a round number, the two versions can differ by floating-point
  rounding. The largest difference found on a 1.7409 m grid was 1.2e-10 m.
- `method="nearest"` at a point exactly on a pixel edge now takes the containing pixel by the
  index rule above. Version 0.5 took a neighbor by a tie rule.
- On an in-memory array, `method="nearest"` now gives NaN at a point exactly on an edge that
  the geometry rule above puts outside the raster, such as the east edge of a north-up
  raster. Version 0.5 returned the edge pixel's value there.

### Inputs and missing data

These changes apply to every mode.

- A DataArray in memory is now sampled from its own values. Version 0.5 read the file named
  in the array's encoding whenever there was one. An array with another band selected,
  edited values or shifted coordinates gave the file's first band in version 0.5. It now
  gives its own values.
- A lazy DataArray is now read from its file only when the sampler can prove that it is the
  array `rioxarray.open_rasterio` returned for that file. Version 0.5 read the file for any
  lazy array that named one. A lazy array with another band selected now raises. A dask
  array changed after the open now raises.
- A lazy DataArray with no source file now raises. Version 0.5 loaded it whole.
- A DataArray in memory with unevenly spaced x or y coordinates now raises. A DataArray in
  memory with a single row or column now raises. Version 0.5 sampled both kinds by their
  coordinates.
- A file band with a scale or an offset now raises. Version 0.5 returned the raw stored
  values. An array decoded with `mask_and_scale=True` and loaded is sampled.
- A pixel under the file's per-dataset mask band is now missing data. Version 0.5 returned
  its stored value.
- A path is now opened with GDAL's sidecar files read and the pixel-is-point origin
  correction kept, whatever the caller's GDAL configuration. Version 0.5 opened it under the
  caller's configuration.

## Gradients, slope and aspect: `sample_gradient`, `window_gradient`

- **Window.** `(2 ky + 1) x (2 kx + 1)` pixels centered on the pixel that contains the point.
  Give `k`, one whole number of pixels for both axes, or `length`. With `frame="true"` the
  length is ground meters, and each axis gets its own half-width from the ground size of a
  pixel at the point, `gx` and `gy`: `kx = max(1, floor(length / (2 gx) * (1 + EPS_K) + 0.5))`,
  and the same for `ky`. With `frame="grid"` the length and the pixel sizes are CRS units.
  `EPS_K` is 2e-3, so a length that is nominally a half-integer number of pixels rounds up
  anywhere in a grid whose scale factor is within 0.2 % of 1. The smallest window is 3 x 3.
- **Length scale.** The window length is part of the definition. Slopes over windows of
  different ground length are different quantities.
- **Fit.** The gradient is that of a plane fitted by weighted least squares with the weights
  of Horn (1981): 2 on the center row and column, 1 elsewhere and 0 at the center. On a
  window with every pixel valid the fit equals the Horn formula. At `k = 1` the fit is the
  3 x 3 slope that `gdaldem` computes.
- **Full windows by default.** The gradient is NaN unless every pixel of the window is
  valid. `count` and `valid_fraction` report the valid pixels and their share of the window.
- **Constant windows.** A window whose valid pixels all hold one value has gradient and
  slope exactly 0 and aspect NaN, for any height data type. `constant` is True for such a
  window, also where the gradient itself is NaN. Heights are compared as the float64 values
  the sampler reads, so 64-bit integers beyond 2^53 that differ by less than float64 can
  hold compare as equal. In a lidar DEM a constant window usually
  marks a hydro-flattened surface, which holds an assigned level and not a measured one. A
  caller that excludes those points should test `constant`. A slope of exactly 0 is a weaker
  test, because a window of integer heights that is not constant can also sum to exactly 0.
- **Partial windows on request.** `min_valid_fraction` below 1 accepts a window with that
  share of valid pixels. The plane is then fitted on the pixels present. Its three parameters
  are solved together, so the result stays exact on a plane. On real terrain the result is
  the gradient of the valid part of the window, which is no longer centered on the point.
  Use `valid_fraction` to tell those gradients apart. The point's own pixel has weight 0 in
  the fit, so a point on a void pixel can get a gradient from its neighbors. No minimum count
  applies: at 0, three valid pixels that are not in one line give a gradient, and it is as
  noisy as those pixels. `window_gradient` is the same fit for a caller that holds the
  windows as arrays.
- **Returned.** `dzdx` and `dzdy` along the grid axes, in height units per CRS unit.
  `slope_grid` and `aspect_grid` from them, with the CRS linear unit and the height unit
  converted to meters; they are left out on a geographic raster. With `frame="true"`, also
  `dzde`, `dzdn`, `slope_true` and `aspect_true` on the ground, toward true east and north.
  Aspect is the downhill direction in degrees clockwise from north, as `gdaldem aspect`
  reports it, and is NaN on flat ground. `gdaldem` measures from grid north, so its number
  is `aspect_grid`. `kx`, `ky`, and `window_x`, `window_y` are the half-widths and the ground
  extent in meters of the pixels used. `window_x` and `window_y` are always returned. They
  are NaN at a point where the package has no local map. That happens on a raster with no
  CRS, and with `frame="grid"` where the CRS or the point has no map, such as a point very
  near a pole.
- **Points with no local map.** `frame="true"` needs the local map at every point inside the
  raster. `sample_kernel` and `sample_gradient` raise a `ValueError` for the whole call when
  one such point has none. That covers a point within about 220 m of a pole on a projected
  raster, a point above 89 degrees latitude on a geographic raster, and grid coordinates
  outside the projection's domain. Mask those points first, or use `frame="grid"`.
- **Height unit.** Heights are converted to meters by the unit of the CRS's height axis. A
  raster with a 2-D CRS is taken as meters, and that is logged. A raster with heights in feet
  and a 2-D header needs `declared_crs` with its compound CRS.
- **Warning.** With `length`, a `UserWarning` is raised once per call where a window exceeds
  1.5 times the request. `window_x` and `window_y` say how much ground the slope spans.

For a 40 m request the windows are:

| Raster | `kx`, `ky` | `window_x` x `window_y` |
|---|---|---|
| UTM, 1 m pixels | 20, 20 | 41.0 x 41.0 m |
| UTM, 10 m pixels | 2, 2 | 50.0 x 50.0 m |
| UTM, 30 m pixels | 1, 1 | 90.0 x 90.0 m |
| UTM, 90 m pixels | 1, 1 | 270.1 x 270.1 m |
| EPSG:4326, 1 arc-second, latitude 36.1 | 1, 1 | 75.0 x 92.5 m |
| EPSG:4326, 1 arc-second, latitude 70 | 2, 1 | 53.0 x 93.0 m |
| EPSG:4326, 3 arc-seconds, latitude 36.1 | 1, 1 | 225.1 x 277.4 m |

A caller that needs a 40 m slope on a 30 m raster takes the slope from a finer raster, and can
test `window_x` to enforce that.

## Coarse pixels

The choice between a kernel mean and a value at the point depends on the ratio of the pixel
size `p` to the kernel length `L`. The table compares each with the true mean of a synthetic
terrain over the kernel. The pixels hold area averages of the terrain. Each row has 500
points at random azimuths, and the width is 11 m. The rows are examples; the pattern by
`p / L` is the guidance.

| Pixel | `L` | `p / L` | NMAD of the error: kernel mean | bilinear at the point | nearest |
|---|---|---|---|---|---|
| 1 m | 40 m | 0.025 | 0.001 m | 0.496 m | 0.494 m |
| 1 m | 20 m | 0.05 | 0.001 m | 0.313 m | 0.312 m |
| 5 m | 40 m | 0.125 | 0.020 m | 0.373 m | 0.427 m |
| 5 m | 20 m | 0.25 | 0.030 m | 0.185 m | 0.311 m |
| 10 m | 40 m | 0.25 | 0.079 m | 0.280 m | 0.454 m |
| 10 m | 20 m | 0.5 | 0.109 m | 0.094 m | 0.345 m |
| 30 m | 40 m | 0.75 | 0.431 m | 0.411 m | 0.697 m |
| 30 m | 20 m | 1.5 | 0.618 m | 0.591 m | 0.743 m |
| 90 m | 40 m | 2.25 | 1.794 m | 1.708 m | 1.940 m |
| 90 m | 20 m | 4.5 | 1.974 m | 1.856 m | 2.042 m |

Use the kernel mean up to `p / L` of about 0.25. Near 0.5 the two are about equal. From about
0.75 up, bilinear interpolation at the point is slightly better and both errors grow with the
pixel. `nearest` is the worst of the three at every size, so it is for class rasters, not for
heights off fine grids.

## Reads and memory

Points are grouped into reads. A group is split when its read would take more than
`max(4 * window pixels, 4096)` pixels per point, and no read exceeds `block` x `block` pixels.
On a 3000 x 3000 raster, 500 scattered points with 41 x 41 windows take 232 reads that cover
2.5 times the pixels the windows need. A fixed cap of 65,536 pixels per point took one read of
10.7 times the needed pixels. A DataArray in memory is read by window slices and never copied
whole.

The sampler is for local or in-region rasters. A remote file costs more per read, and the
grouping makes more and smaller reads than one large read would.

## Recipes

- **An array in memory.** Give a DataArray pixel-center coordinates and a CRS:
  `xr.DataArray(z, dims=("y", "x"), coords={"y": yc, "x": xc}).rio.write_crs(crs)`. A
  `rasterio.io.MemoryFile` dataset is an open dataset and works as one.
- **Several quantities at the same points.** Each call given a path opens the file and reads
  its pixels again, and on a compressed raster the read is most of a small call. Open the
  raster once and give the open dataset to every call. GDAL then keeps the decoded blocks
  between calls:

  ```python
  with rasterio.Env(GDAL_PAM_ENABLED="YES", GTIFF_POINT_GEO_IGNORE=False):
      with rasterio.open(path) as ds:
          z = sample_points(ds, x, y, points_crs=crs, method="nearest")
          g = sample_gradient(ds, x, y, points_crs=crs, length=40.0)
          k = sample_kernel(ds, x, y, points_crs=crs, shape="rectangle",
                            length=40.0, width=11.0, azimuth=az)
  ```

  The `Env` options are the ones a path is opened with. For 1,647 points along one track of
  a 12,000 x 12,000 LZW Float32 raster, the three calls took 0.14, 0.33 and 0.47 ms per point
  from a path, and 0.005, 0.08 and 0.35 ms per point from an open dataset.
- **A window counted in pixels.** `sample_gradient(k=K)` is already in pixels. A kernel of
  `(2K + 1) x (2K + 1)` pixels is `sample_kernel(shape="rectangle", frame="grid", azimuth=0,
  length=(2K + 1) * |e|, width=(2K + 1) * |a|)` at the containing pixel's center. A pixel-count
  window and a kernel in meters give different numbers wherever the ground pixel is not
  square or not the nominal size.
- **Two rasters.** Sample `DSM - DTM` through a VRT, a GDAL virtual raster, whose band is a
  `VRTDerivedRasterBand` with the `diff` pixel function and the two rasters as sources.

## Agreement with other implementations

The tests compare these functions with numbers from a private pipeline's sampler on a
synthetic surface, at 300 points on a 1 m raster and 300 points on a 3 m raster. The two sets
of rules agree in two cases:

- the value of the containing pixel, which is identical to the last bit;
- the slope on a window with every pixel valid, which agrees to 1e-12 degrees.

Where a window has missing pixels, that sampler fits partial windows and this package returns
NaN.

`tests/data/sampler_reference_v2.npz` holds reference outputs of all three functions on
synthetic rasters at 0.5, 1, 3 and 30 m, for consumers to compare with. Its kernel and window
sizes are examples.
