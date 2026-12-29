# Ground motion between epochs: `groundcontrol.motion`

`groundcontrol.motion` moves points measured at one time to the epoch of a reference surface,
and converts them to its CRS. It is experimental and under active development. It exists so
that ground motion is removed once, by one rule, with a record that says what was removed and
what was not.

A point measured by a satellite in 2022 in ITRF2014 and a lidar surface in NAD83(2011) at
epoch 2010.0 differ by the ground motion over 12 years. Most of that is the motion of the
plate, which the frame conversion removes. The rest is motion inside the plate: a few
millimeters per year in most places, centimeters per year near plate boundaries, in
subsidence basins and in areas of glacial rebound.

## Functions

| Function | What it does |
|---|---|
| `to_reference(x, y, z, *, src_crs, dst_crs, coord_epoch, target_epoch, motion="auto", ...)` | The entry point. Moves points to `target_epoch` in `dst_crs`, choosing a route per row. |
| `to_frame_at_epoch(x, y, z, *, src_crs, dst_crs, coord_epoch, target_epoch, ...)` | The station route alone: station velocities to `target_epoch`, then the conversion at that epoch. |
| `merge_records(records)` | One record for several `to_reference` calls over chunks of one point set. |
| `moved_marks(table)` | The marks `propagate_epoch` and `transform_points` leave on a table they moved, read before moving points again. |
| `motion_state.motion_record(...)`, `residual_motion_terms(record)`, `summarize_motion_states(groups)` | The motion record of a point set, the motion terms still in it, and the state lines. |

Each function that moves points returns its result and a record. Epochs are decimal years.

```python
import numpy as np
from groundcontrol import motion as M

lon, lat, h = np.array([-122.33]), np.array([47.61]), np.array([100.0])

# ITRF2014 points measured at 2022.4, against a NAD83(2011) surface at epoch 2010.0
(x, y, z), record = M.to_reference(lon, lat, h, src_crs="EPSG:7912", dst_crs="EPSG:6319",
                                   coord_epoch=2022.4, target_epoch=2010.0)
print(record["tiers"])      # how many rows took each route
print(record["state"])      # the state lines
```

## Routes

With `motion="auto"` each row takes the first route that applies:

1. **A named operation.** When the caller passes `require_operation` (a national deformation
   model pinned by name), every row is converted through it at its own epoch.
2. **Station velocities.** The velocity at each point is interpolated from GNSS stations
   within `radius_km` (default 75 km, at least 3 stations, the median of up to 15). The point
   is moved to `target_epoch` in the dynamic frame, then converted at that epoch. The station
   table is the Nevada Geodetic Laboratory MIDAS table in IGS14, read through the package
   cache, or a table the caller passes with its frame stated. Rows with too few stations
   nearby take the stations within `wide_radius_km`, where those stations agree with each
   other. With `motion="auto"` the default is 200 km and `wide_radius_km=None` turns the
   wider search off. `motion="observed"` and `to_frame_at_epoch` search wider only when the
   caller passes a radius.
3. **A plate model.** Rows with no usable stations take the plate model passed as
   `plate_model` (`"itrf2020"` names the bundled ITRF2020 plate motion model). When the
   target is on a global frame (ITRF, IGS, WGS 84) the bundled model is used by default,
   because the next route would leave the whole plate motion in those rows. There is no
   default for a target that moves with a plate.
4. **The conversion at the row's own epoch** (the rigid route), for rows still not moved.
   Into a frame that moves with a plate this removes that plate's motion.

Rows on routes 3 and 4 keep the motion inside the plate, and a row on another plate than the
target frame's keeps the motion between the two plates unless a plate model is passed. The
state lines say so with their row count. `motion="observed"` uses route 2 only and stops when
a row cannot be moved; `motion="rigid"` uses route 4 for every row.

`auto` uses no station velocity for any row in two cases, named in
`record["station_route_skipped"]`. The station table is not read in either.

- `"correction_holds_motion"`: a correction declared `correction_motion="crossing_average"`
  with no per-row term passed. `correction_motion` says what ground motion a geolocation
  correction already holds: `"none"` (it holds no ground motion), `"crossing_average"` (it
  holds the average motion of the points it was solved from) or `"unknown"` (the caller
  cannot tell). See "A correction that already holds motion" below.
- `"frame_not_supported"`: a dynamic frame the station velocities are not consistent with,
  such as an ETRF realization. Into a target that moves with a plate the rows take route 4.
  Into a global frame the call is refused, because route 4 would leave the whole plate
  motion.

A row with no coordinate epoch is NaN on every route. A station table that cannot be read
stops the call: the fallback order is for places with too few stations, not for a missing
table.

`record["row_tier"]` holds a code per row (`TIER_CODES`). `TIERS_MOVED` names the tiers a
velocity moved, and `TIERS_AT_TARGET_EPOCH` the tiers whose rows are at the target epoch.

## Heights

The station up rate is applied by default (`vertical="station"`). `vertical="frame"` changes
heights only by the frame conversion. Three cases have their own handling:

- **Stations that disagree.** Rows whose nearby stations differ in up rate by more than
  `spread_threshold_mm_yr` (default 4 mm/yr) are still moved, counted in the record, and named
  in a state line.
- **A surface labeled at an epoch but surveyed later.** A lidar surface labeled epoch 2010.0
  holds heights from the day it was flown. `survey_epoch` states that date, and the up rate is
  then applied only from the row's epoch to the survey date. Without it, a state line marks
  calls that removed more than 2 cm of up motion back to the reference epoch. A survey date
  limits the station up rate only. A row that takes a plate model is moved to `target_epoch`
  in all three components.
- **Earthquakes.** Station velocities are steady rates. When a station in range records an
  earthquake step of 10 mm or more inside the interval, a state line says the step is not
  modeled. The step catalog is read through the package cache, which downloads it again when
  the cached copy is older than its age limit. With the network off the cached copy is read
  whatever its age. `record["steps"]["catalog"]` holds the source, the path, the checksum, the
  file time and the age in days. A failed download, a missing file, or a file with no step
  line in it gives the line `EARTHQUAKE STEPS NOT CHECKED`.

## A correction that already holds motion

A geolocation correction solved against a reference surface holds the average ground motion
of the points it was solved from. Applying it and then a station velocity would remove motion
twice. The caller declares the correction (`correction`, `correction_motion`) and, where the
motion term is known per row, passes it (`correction_motion_enu` with
`correction_motion_source`). Rows on the station route then have the term taken out before
the station velocity is applied. Rows on the other routes keep the points as given.

Without the term, `auto` uses no station velocity, so the motion inside the plate is not
removed twice. What is still owed is the plate's own motion:

- into a frame that moves with a plate, every row takes the conversion at its own epoch,
  which removes it;
- into a global frame, or when a plate model is named, every row takes the plate model (a
  row on no modeled plate takes the conversion at its own epoch, as does every row when
  `plate_model=None` is passed).

The motion inside the plate stays as the correction left it (`MOTION PARTLY REMOVED`), and no
station up rate is applied.

The plate model used here is the bundled one with one plate for every row: the plate of the
frame the correction was solved against, recorded as `record["reference_plate"]`. A
correction solved against a NAD83(2011) surface holds the average motion relative to North
America, so a row on the Pacific side of California already holds its motion relative to
North America, less that average. Taking the Pacific plate's motion out of it would remove
0.3 to 0.5 m per decade a second time. The reference plate is found in this order:

1. `correction_reference`, when passed: the CRS of the reference surface the correction was
   solved against, or a plate name of the ITRF2020 plate motion model (`"NOAM"`);
2. the target CRS, when it moves with a plate;
3. the source CRS, when it moves with a plate.

NAD83(2011) and NAD83(CSRS) version 2 and later are North America by definition, and the
ETRF realizations are Eurasia. The plate of any other frame is measured from the frame's own
rate against each modeled plate, and no plate is returned where two plates are nearly as
close. Between two global frames with no `correction_reference` the call is refused
(`correction_reference_not_stated`). The call is refused the same way when the target is
global and no plate is found for the source frame. A `correction_reference` given as a CRS
for which no plate is found is refused (`correction_reference`); pass the plate by name. A
target that moves with a plate for which none is found takes the conversion at each row's own
epoch when neither `plate_model` nor `correction_reference` is passed, and the record holds
no `reference_plate`. A `correction_reference` on a global frame
is refused as well (`correction_reference`): such a correction holds the plate's motion too,
and `motion="rigid"` is the caller's route for it. `correction_reference` is read only on
this path; on any other path it is recorded and not judged. It is read there when the caller
passes a plate model object of their own as well: the object is used as given, and a
reference on a global frame is still refused. A chunk with no row that can be converted reads neither
the reference nor a station table. It is one CRS or plate name per call: for a
correction solved against several references, call once per reference or pass the per-row
term.

Rows that lie off the reference plate carry the state line `OTHER PLATE`. A plate model
object of the caller's own is used as given, with no reference plate and no such line.

`auto` refuses a declared correction whose motion is `"unknown"` or not stated (reason
`correction_motion_not_stated`): state `"none"` or `"crossing_average"`, or choose
`motion="rigid"` or `"observed"`, which run with the line `MOTION UNKNOWN`.

## State lines

`record["state"]` is a list of fixed lines over all rows, each with its row count where rows
differ. The lines are constants in `motion_state.STATE`; a caller prints them as written.

| Line begins | Meaning |
|---|---|
| `MOTION OK` | Plate motion and motion inside the plate were each removed once. |
| `MOTION NOT REMOVED` | Motion inside the plate is still in the points. |
| `MOTION PARTLY REMOVED` | A correction removed an average, not the local motion. |
| `OTHER PLATE` | With a correction that holds motion: the row lies off the plate the correction was solved against, and keeps its motion relative to that plate less the correction's average. |
| `MOTION COUNTED TWICE` | A correction and the station route both removed motion inside the plate. |
| `PLATE MOTION NOT REMOVED` | The points are at their own epochs in a moving frame, or the conversion ran at a fixed epoch. |
| `MOTION UNKNOWN`, `MOTION UNDECLARED` | What a correction holds, or how the points reached their epoch, was not stated. |
| `LIDAR EPOCH ASSUMED`, `REFERENCE EPOCH UNKNOWN` | The reference surface's epoch was assumed, or it states none. |
| `STATION VELOCITY FROM A WIDE SEARCH` | Stations farther away set the velocity. |
| `STATION VELOCITIES DISAGREE`, `STATION UP RATES DISAGREE` | Nearby stations differ by more than the threshold. |
| `STATION UP RATE NOT APPLIED`, `UP MOVE RESTS ON THE REFERENCE EPOCH`, `UP MOTION ...` | How heights were handled. |
| `EARTHQUAKE STEPS NOT MODELED`, `EARTHQUAKE STEPS NOT CHECKED` | Steps inside the interval, or no step catalog could be read. |
| `POINTING NOT CORRECTED` | No geolocation correction was applied. |

The two `UP MOTION` lines about a correction count only the rows whose heights the station up
rate moved. A row that was already at the target epoch is not in them.

## CRS identity in the record

`source_crs` and `target_crs` hold the names of the two CRSs. Two CRSs can share a name and
have different definitions, such as a projected CRS with another false easting. The records of
`to_reference` and `to_frame_at_epoch` therefore also hold `source_crs_sha256` and
`target_crs_sha256`. Each is the SHA-256 of the whole CRS definition without its identifiers,
usage and remarks, and is the same for one CRS built from a code, from its WKT or from its
JSON. `merge_records` refuses records whose digests differ, and the merged record carries the
digests. A record without them is compared by name.

## Refusals

`MotionUnavailable` is raised when points cannot be moved as asked. Its `reason` is one of
`REFUSAL_REASONS`: `station_table_missing`, `station_table_fetch_failed`, `station_frame`
(the frame of a station table is not stated, or is plate-fixed), `frame_not_supported`,
`rows_not_moved`, `mixed_tiers`, `correction_motion_not_stated`,
`correction_reference_not_stated` and `correction_reference`. Conversion refusals are those of
[`groundcontrol.transform`](transform.md).

## Limits

- Station velocities are steady rates. Earthquake steps, postseismic motion and seasonal
  motion are not modeled.
- A plate model removes rigid plate motion only. A state line for a plate-model row on a
  plate-fixed target reads `MOTION NOT REMOVED`, though the plate model moved the row.
- Polar station networks include monuments on glaciers. The wide search is not used where
  its stations disagree, and such rows fall to the plate model.
- National deformation models are used only when named with `require_operation`.
