# Coordinate conversion: `groundcontrol.transform`

`groundcontrol.transform` converts heights between vertical references and positions between
reference frames. It is experimental and under active development. It exists so that every
package that uses groundcontrol selects a PROJ operation by one rule, refuses the same cases,
and writes the same record of what was done.

The existing functions `get_transformer` and `transform_points` are unchanged and do not
call it yet.

## Functions

| Function | What it returns |
|---|---|
| `height_offset(x, y, z=None, *, crs, src_vertical, dst_vertical, ...)` | Meters to add to each height to change its vertical reference, at fixed positions. `h_dst = h_src + offset`. |
| `transform_xyz(x, y, z, *, src_crs, dst_crs, coord_epoch=None, ...)` | Converted coordinate arrays between two 3D or compound CRSs. |
| `frame_shift(lon, lat, h, *, src_crs, dst_crs, src_coord_epoch, ...)` | East, north and up displacement in meters between two reference frames at an epoch. |
| `select_route(src, dst, bounds_4326, ...)` | One PROJ transformer and the details of the selection. |
| `transform_record(...)` | The record of one conversion as a dictionary that `json.dumps` accepts. |
| `vertical_of(crs)` | The vertical reference a CRS declares: its vertical CRS, or `"ellipsoid"` for a 3D CRS. |
| `height_crs(crs, vertical)` | The CRS of positions in `crs` with heights on `vertical`. |
| `frame_kind(crs)` | `"realization"`, `"ensemble"` or `"generic"` for the horizontal datum of a CRS. |
| `on_frame(crs, frame_crs)` | The horizontal CRS of `crs` with its datum replaced by that of `frame_crs`. Nothing is converted. |
| `ellipsoid_difference(a, b)` | How the ellipsoids of two CRSs differ. |

Every function that converts returns its result and a record. A vertical reference is a
vertical CRS such as `"EPSG:5703"`, or the string `"ellipsoid"`. It is never guessed.

```python
import numpy as np
from groundcontrol import transform as T

lon, lat = np.array([-122.33]), np.array([47.61])

# NAVD88 heights to ellipsoidal heights on NAD83(2011)
offset, record = T.height_offset(lon, lat, crs="EPSG:6318",
                                 src_vertical="EPSG:5703", dst_vertical="ellipsoid")

# ITRF2014 ellipsoidal heights at epoch 2020.0 to NAD83(2011) + NAVD88
(x, y, H), record = T.transform_xyz(lon, lat, np.array([100.0]), src_crs="EPSG:7912",
                                    dst_crs="EPSG:6318+5703", coord_epoch=2020.0)
```

## How one operation is selected

PROJ often offers several operations between two CRSs. The module asks PROJ for the
operations over the area of the coordinates, with ballpark operations excluded, and takes the
first. It then applies the rules below. Operations whose stated accuracy is within
`accuracy_tolerance_m` (default 0.05 m) of the best are evaluated at the center of the area.
The selection is refused as ambiguous when their results differ by more than
`ambiguity_threshold_m` (default 0.01 m). The arguments `geoid=` and `require_operation=`
narrow the candidates by grid name or by operation name. An available operation without the
required name does not stop the fetch of a grid that the required operation needs.

The area is that of the rows that are converted. A row with a coordinate or height that is not
finite takes no part. Longitudes may be on the -180 to 180 branch or on the 0 to 360 branch:
they are wrapped to -180 to 180 for the area only, and PROJ gets the coordinates as given.
Positions on both sides of the 180 degree meridian raise `ValueError` on either branch.
Convert them in parts.

## Checked routes

The module holds a lookup of checked routes. The lookup covers the common frames and vertical
datums of North America and the global frames. The lookup classifies the selected route. The
lookup never changes which route is selected.

| Side | In the lookup |
|---|---|
| Frames | NAD83(2011); ITRF2008, ITRF2014, ITRF2020; WGS 84 (G1674), (G1762), (G2139) and (G2296) |
| WGS 84 ensemble (EPSG:4326, EPSG:4979) | only where both sides are on the ensemble, as in an EGM2008 height to an ellipsoidal height |
| NAVD88 | on NAD83(2011), through GEOID18 (`us_noaa_g2018u0.tif`) in the conterminous US and GEOID12B (`us_noaa_g2012ba0.tif`) in Alaska |
| EGM2008 | on the WGS 84 ensemble and on the four WGS 84 realizations, through `us_nga_egm08_25.tif` |
| EGM96 | on the WGS 84 ensemble, through `us_nga_egm96_15.tif` |
| Bare NAD83 + NAVD88 (EPSG:5498) | to and from ellipsoidal NAD83(2011), through the horizontal NADCON5 grids and GEOID18 |

A checked route has a fixed shape. A change of frame is a Helmert step. A frame change with no
Helmert step is accepted only between a WGS 84 realization and an ITRF. A height step uses
the grid listed above for that vertical datum. The route holds no other grid, no deformation
model and no constant offset. A route is not a checked one in three further cases:

- The route holds a registered operation that is not a leg of the lookup. The legs are the
  Helmerts among NAD83(2011) and the three ITRFs, the operation that ties each WGS 84
  realization to its ITRF, the height operations of the table, and the NADCON5 chain. A
  route through the WGS 84 ensemble or through another national frame is not a checked one.
- The route holds a registered Helmert from one WGS 84 realization to another. Such a route
  differs from the route through the ITRFs by up to 65 mm in height and 28 mm in position at
  a test point near Seattle at epoch 2020.
- Operations of similar stated accuracy disagreed and `on_ambiguous="first"` took the first.

Some pairs of these frames and vertical datums are refused at the default settings. The refusal
comes from the selection rule and not from the lookup. The sizes below are for four test points
in the United States at epochs 2010 to 2026, with PROJ 9.9.

| Pair | Refusal | Why | What to pass |
|---|---|---|---|
| EGM96 on a WGS 84 realization | `WeakRouteError` | PROJ states 5 m, because its operation goes through the ensemble. | `max_accuracy_m=5.0` accepts the route. The route is then outside the lookup. |
| WGS 84 (G1762) and ITRF2014; WGS 84 (G2139) and ITRF2008 | `AmbiguousRouteError` | Two routes are stated at 0.02 m and differ by 0.017 to 0.022 m. One goes through the ITRFs. The other uses the direct Helmert between two WGS 84 realizations. | `require_operation` with the name of the operation that ties the realization to its ITRF. |
| EGM2008 on a WGS 84 realization, and ellipsoidal heights on an ITRF or NAD83(2011) | `AmbiguousRouteError` | PROJ also offers routes that read the grid on another WGS 84 realization. The routes differ by 0.06 to 0.09 m. | Two calls: the height to the ellipsoid on the same realization, then the change of frame. |

The name to pass is `WGS 84 (G1762) to ITRF2008 (1)` or `WGS 84 (G2139) to ITRF2014 (1)`. A
conversion from the ITRF takes the same name with `Inverse of ` in front. The named route is a
checked one. `on_ambiguous="first"` also returns PROJ's first route, and `validated` is then
`False`.

```python
(x, y, z), record = T.transform_xyz(lon, lat, h, src_crs="EPSG:7665", dst_crs="EPSG:7912",
                                    coord_epoch=2020.0,
                                    require_operation="WGS 84 (G1762) to ITRF2008 (1)")
```

EGM2008 on a WGS 84 realization converts to and from NAVD88 on NAD83(2011) in one call.

PROJ versions state different accuracies. PROJ 9.5 states EGM2008 on WGS 84 (G2139) at 5 m, and
the default limit refuses it.

The test suite compares these routes with a computation built from single steps: NAVD88 to
ellipsoidal NAD83(2011) in the conterminous US and in Alaska, EGM2008 and EGM96 to
ellipsoidal heights on the WGS 84 ensemble, EGM2008 to ellipsoidal heights on WGS 84
(G2139), NAVD88 to ITRF2014, NAVD88 to EGM2008 on WGS 84 (G2139), and the height of
EPSG:5498 to and from ellipsoidal NAD83(2011). The single height step is a direct read of
the grid file. The frame step is PROJ's Helmert between the two 3D geographic CRSs. For
other pairs of the lookup the suite checks the label of the selected route and not its
numbers, and the suite does not select every pair.

The selection dict and the record carry the result. `validated` is `True` for a checked route
and `False` for any other route. `validated_note` names the pair, or says what is outside the
lookup. A conversion that selected no PROJ operation has `validated` set to `None`. A geoid
grid given by path is such a conversion.

A route outside the lookup is still converted. The module does not check the result. The
result can be wrong by more than the accuracy that PROJ states. Three shapes are known to give
wrong heights:

- A national compound CRS whose height grid belongs to another reference frame. The difference
  in ellipsoidal height between the two frames is left out.
- Two ellipsoidal CRSs that PROJ joins only by horizontal grids. The change in height between
  the two frames is left out.
- NGVD29 heights on a NAD83 realization older than NAD83(2011), converted with
  `transform_xyz`. The height is off by up to 0.17 m at five test points. `height_offset`
  gives the right height for the same points.

`UnvalidatedRouteWarning` is the signal. The module issues it for every route outside the
lookup and logs the same message. A caller that accepts checked routes only can turn the
warning into an error:

```python
import warnings
from groundcontrol.transform import UnvalidatedRouteWarning

warnings.simplefilter("error", UnvalidatedRouteWarning)
```

A process that turns every warning into an error gets the same effect for every route outside
the lookup.

## When a conversion is refused

A refused conversion raises a subclass of `TransformRefused` and returns nothing. The
exception's `diag` attribute holds the candidates and the reason.

| Error | Case |
|---|---|
| `NoRouteError` | PROJ has no operation without a ballpark step, or none that meets `geoid=` or `require_operation=`. |
| `MissingGridError` | A grid file is missing and may not be fetched, or the fetch failed. |
| `UnknownAccuracyError` | PROJ states no accuracy for an operation that changes a datum. `allow_unknown_accuracy=True` accepts it. |
| `WeakRouteError` | The stated accuracy of the selected operation is worse than `max_accuracy_m` (default 1 m). A route stated at exactly the limit is accepted, except a change of datum that changes no coordinate, which is refused at the limit. |
| `AmbiguousRouteError` | Operations of similar stated accuracy disagree. `on_ambiguous="first"` takes PROJ's first with a warning. |
| `OutsideAreaError` | The coordinates are outside the operation's area of use. |
| `MovesPositionsError` | A height conversion would move positions by more than 1 mm. |
| `OutsideGridError` | A coordinate is outside a grid. |
| `NotConvertedError` | A result is not finite, or two different vertical references gave no height change anywhere. |
| `EpochRequiredError` | A time-dependent operation was given no coordinate epoch. |
| `FrameMismatchError` | A vertical datum is paired with a reference frame other than the frame of its height grid. |

Bad arguments raise `ValueError`. Examples are a CRS with no height axis in `transform_xyz`
and a geocentric CRS. Heights in feet raise `TransformRefused`: the module works in meters.

## A vertical datum belongs with the frame of its height grid

A geoid grid gives the separation between a vertical datum and the ellipsoid of one reference
frame. GEOID18 is defined on NAD83(2011). EGM2008 is defined on WGS 84. When NAVD88 heights
are paired with ITRF2014 positions, PROJ changes frame, applies the grid and changes back.
The difference in ellipsoidal height between the two frames drops out of the result. That
difference is 0.3 to 0.8 m between ITRF2014 and NAD83(2011) in the western United States.
PROJ reports the result with the grid's stated accuracy of 0.015 m.

The module refuses this pairing with `FrameMismatchError`:

- `height_offset` refuses when the selected operation reaches its grid through a change of
  frame.
- `transform_xyz` refuses a compound CRS when PROJ's most accurate operation from that CRS to
  ellipsoidal heights on its own frame goes through a step that changes heights.

The conversions that work are these:

- NAVD88 with NAD83(2011), and EGM2008 or EGM96 with WGS 84, convert directly.
- Points on another frame convert with `transform_xyz` when each compound CRS sits on its
  grid's frame. NAD83(2011) + NAVD88 to ITRF2014 is such a conversion.
- NAVD88 with NAD83(1986) converts to a modern frame with `transform_xyz`. PROJ reaches the
  geoid through horizontal grids, which leave heights unchanged. Ellipsoidal heights on
  NAD83(1986) itself are refused.

## Grid files

When a needed grid file is not installed, the module fetches the whole file over HTTP into the
PROJ user data directory. The record holds the file's size and SHA-256. The fetch is refused
when the environment variable `PROJ_NETWORK` is set to a value that turns the PROJ network
off, and when `fetch="never"` is passed. When the PROJ network is already enabled in the
process, PROJ reads grids remotely, and the record says so without a size or checksum.
`fetch="never"` refuses a route whose grid is not a local file.

A grid file given by path (`geoid=<path>`, `geoid_crs=<geographic CRS>`) is used directly.
The positions must be on the grid's own datum.

## The record

The record names the source and target CRS (name and WKT), the operation and its PROJ
pipeline, the stated accuracy, whether the route is a checked one, the grids with their
source, size and checksum, the area, the
candidates that were available and unavailable, the operations compared and their spread, the
rule values in force, the coordinate epoch, summary statistics of the change applied, and the
versions of pyproj, PROJ and the PROJ database.

## Ensembles and generic datums

`frame_kind` returns `"ensemble"` for a datum ensemble such as WGS 84 (EPSG:4326) or ETRS89
(EPSG:4258), and `"generic"` for bare NAD83 (EPSG:4269 and the projections on it) and for a
datum with no name of its own. Such a CRS does not pin down one reference frame. PROJ's
operations from it are null steps or chains with a stated accuracy of decimeters to meters.
A caller can use `frame_kind` to treat such a side as undeclared instead of converting it.

`frame_shift` needs `src_coord_epoch` when the selected operation depends on time, or when
either frame is dynamic. Between two frames fixed to one plate it may be left out.
