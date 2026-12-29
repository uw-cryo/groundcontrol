"""What ground motion is still in a set of points: one record, fixed state lines.

A point set reaches a reference surface's frame and epoch by one of four
routes, and a geolocation correction may have been applied before the points
arrived. The two together decide which of these terms are left in the points:

- ``P``: the pointing (geolocation) error of the sensor.
- ``R``: the rigid plate motion, which a time-dependent frame conversion
  removes with its own rates.
- ``I``: the ground motion inside the plate since the reference epoch
  (observed minus rigid velocity, times the elapsed time). It is not zero in a
  stable interior: the NAD83(2011) conversion's pole differs from the modern
  North America pole by about 2 mm/yr.
- ``Mbar``: the average of ``I`` over the control a correction was solved
  against, which a correction solved through the rigid route holds.

Routes:

- ``'observed'``: every point moved to one epoch with observed station
  velocities, then converted at that epoch. ``R`` and ``I`` are removed once.
- ``'rigid'``: each point converted at its own observation epoch. ``R`` is
  removed and ``I`` is not.
- ``'static'``: a conversion evaluated at one fixed epoch. Nothing is removed.
- ``'none'``: the points were left at their observation epochs in a moving
  frame (points compared with points).

:func:`motion_record` builds the record, :func:`residual_motion_terms` reads
it, and :func:`summarize_motion_states` reports several groups of points
together. These functions report. They never refuse and never move a point.
This module imports only the standard library, so a program can print the
state lines without the geospatial stack.
"""

from __future__ import annotations

import math

__all__ = ["ROUTES", "CORRECTION_MOTION", "EPOCH_BASIS", "STATE", "motion_record",
           "residual_motion_terms", "summarize_motion_states"]

ROUTES = ("observed", "rigid", "static", "none")
CORRECTION_MOTION = ("none", "crossing_average", "unknown")
EPOCH_BASIS = ("declared", "assumed", "unknown")

#: The fixed state lines. A caller prints these verbatim; tests pin them.
STATE = {
    "ok": "MOTION OK: plate and intra-plate motion each removed once",
    "not_removed": "MOTION NOT REMOVED: intra-plate ground motion is still in the points",
    "counted_twice": ("MOTION COUNTED TWICE: the correction table and the velocity route both "
                      "removed intra-plate motion"),
    "partly_removed": ("MOTION PARTLY REMOVED: the table removed a track average, not the "
                       "local intra-plate motion"),
    "other_plate": ("OTHER PLATE: the points lie off the plate the correction was solved "
                    "against, and keep their motion relative to it less the table's average"),
    "plate_static": "PLATE MOTION NOT REMOVED: the transform was evaluated at a fixed epoch",
    "plate_none": ("PLATE MOTION NOT REMOVED: points are at their observation epochs in a "
                   "moving frame"),
    "unknown": ("MOTION UNKNOWN: a correction was applied and what motion it holds is not "
                "declared"),
    "undeclared": "MOTION UNDECLARED: no record of how these points reached their epoch",
    "epoch_assumed": ("LIDAR EPOCH ASSUMED: the reference surface is taken to be at {epoch}, "
                      "not verified"),
    "epoch_unknown": ("REFERENCE EPOCH UNKNOWN: the reference surface states no epoch, so "
                      "the points were not moved to one"),
    "up_in_correction": ("UP MOTION IN THE CORRECTION NOT REMOVED: the table may hold part of "
                         "the up motion the station route also removed"),
    "up_unknown": ("UP MOTION UNKNOWN: what up motion the correction holds is not declared, "
                   "and the station up rate was applied"),
    "up_epoch": ("UP MOVE RESTS ON THE REFERENCE EPOCH: more than 2 cm of station up motion "
                 "was removed back to the reference epoch, which is too much if the surface's "
                 "heights are from its survey date"),
    "wide": ("STATION VELOCITY FROM A WIDE SEARCH: too few stations nearby, so stations "
             "farther away set the velocity"),
    "pointing": "POINTING NOT CORRECTED: no geolocation correction table was applied",
    "spread_h": ("STATION VELOCITIES DISAGREE: horizontal velocities of the nearby stations "
                 "differ by more than the threshold"),
    "spread_u": ("STATION UP RATES DISAGREE: up rates of the nearby stations differ by more "
                 "than the threshold"),
    "up_not_applied": ("STATION UP RATE NOT APPLIED: heights changed by the frame conversion "
                       "only"),
    "steps": ("EARTHQUAKE STEPS NOT MODELED: stations in range record earthquake steps inside "
              "the interval"),
    "steps_unknown": ("EARTHQUAKE STEPS NOT CHECKED: no step catalog could be read for the "
                      "stations in range"),
}


def motion_record(route: str, *, source_crs=None, target_crs=None, target_epoch=None,
                  observation_epoch_range=None, operation=None, operation_accuracy_m=None,
                  velocity_source=None, correction=None, correction_motion: str | None = None,
                  lidar_epoch_basis: str | None = None, velocity_flags=None,
                  reference_epoch: float | None = None, up_rate: str | None = None,
                  step_events: int | None = None, correction_motion_removed: bool = False,
                  correction_motion_up: str | None = None,
                  correction_motion_up_removed: bool = False,
                  correction_motion_source: dict | None = None,
                  step_largest: dict | None = None) -> dict:
    """The record of how one group of points reached its frame and epoch.

    One record describes points that share a route and a correction
    declaration. ``target_epoch`` is a decimal year, or ``'observation'`` for
    the rigid and none routes. ``velocity_source`` is None or a dict (name,
    station frame, file hash, file date, selection rule). ``correction`` is
    None or the caller's name and version of a geolocation correction already
    applied; ``correction_motion`` says what motion that correction holds:
    ``'none'`` (pointing only), ``'crossing_average'`` (solved through the
    rigid route, so it holds ``Mbar``) or ``'unknown'``. With a correction and
    no statement it is ``'unknown'``. ``lidar_epoch_basis`` is ``'declared'``,
    ``'assumed'``, ``'unknown'`` (the surface states no epoch and none was
    assumed, so nothing could be moved to it) or None when there is no
    reference surface.
    ``velocity_flags`` is None or ``{'n_rows', 'moved', 'horizontal_spread',
    'up_spread', 'up_epoch', 'wide'}``: the group's row count, how many of
    them were moved over an interval, how many took a velocity from stations
    that disagree by more than the lookup's threshold, how many had more
    than 2 cm of station up motion removed back to a reference epoch with no
    survey date stated, and how many took their velocity from the wider
    second search. ``reference_epoch``
    is the reference surface's epoch where ``target_epoch`` does not hold it
    (the rigid route); the assumed-epoch line names it. ``up_rate`` is
    ``'applied'``, ``'not_applied'`` or None: whether the observed route moved
    heights by the station up rate. ``step_events`` is the number of catalog
    earthquake events, at stations in range, inside the interval the points
    were moved over, that pass the caller's size screen, or ``'unknown'``
    when no catalog could be read; the move does not model them.
    ``step_largest`` is None or ``{'text', 'rough_size_mm'}`` for the largest
    such event; its text is added to the printed line.

    ``correction_motion`` speaks for east and north. ``correction_motion_up``
    says the same for up and takes the same values; None means the same as
    ``correction_motion``. ``correction_motion_removed`` is True when the
    motion a ``'crossing_average'`` correction holds was taken out of these
    points before the observed route moved them, so the motion is removed
    once; ``correction_motion_up_removed`` says the same for up.
    ``correction_motion_source`` is the caller's description of the removed
    term (table and term versions, velocity source, averaging rule).
    """
    if route not in ROUTES:
        raise ValueError(f"route must be one of {ROUTES}, got {route!r}")
    if correction is None:
        if correction_motion not in (None, "none"):
            raise ValueError("correction_motion is stated but no correction is named")
        correction_motion = "none"
    elif correction_motion is None:
        correction_motion = "unknown"
    if correction_motion not in CORRECTION_MOTION:
        raise ValueError(f"correction_motion must be one of {CORRECTION_MOTION}, "
                         f"got {correction_motion!r}")
    if correction_motion_up is None:
        correction_motion_up = correction_motion
    if correction_motion_up not in CORRECTION_MOTION:
        raise ValueError(f"correction_motion_up must be one of {CORRECTION_MOTION}, "
                         f"got {correction_motion_up!r}")
    if correction is None and correction_motion_up != "none":
        raise ValueError("correction_motion_up is stated but no correction is named")
    if correction_motion_removed and (correction_motion != "crossing_average"
                                      or route != "observed"):
        raise ValueError("correction_motion_removed goes with the observed route and a "
                         "correction declared correction_motion='crossing_average'")
    if correction_motion_up_removed and (correction_motion_up != "crossing_average"
                                         or route != "observed"):
        raise ValueError("correction_motion_up_removed goes with the observed route and "
                         "correction_motion_up='crossing_average'")
    if lidar_epoch_basis is not None and lidar_epoch_basis not in EPOCH_BASIS:
        raise ValueError(f"lidar_epoch_basis must be one of {EPOCH_BASIS} or None, "
                         f"got {lidar_epoch_basis!r}")
    if lidar_epoch_basis == "unknown" and (
            route == "observed" or reference_epoch is not None
            or target_epoch not in (None, "observation")):
        raise ValueError("lidar_epoch_basis='unknown' goes with no reference epoch, no numeric "
                         "target_epoch and no move to one (not the observed route)")
    if step_largest is not None and not (isinstance(step_largest, dict)
                                         and isinstance(step_largest.get("text"), str)):
        raise ValueError("step_largest is None or a dict with 'text' and 'rough_size_mm'")
    if up_rate not in (None, "applied", "not_applied"):
        raise ValueError(f"up_rate must be 'applied', 'not_applied' or None, got {up_rate!r}")
    if route in ("rigid", "none") and target_epoch is None:
        target_epoch = "observation"
    rng = observation_epoch_range
    if rng is not None:
        rng = (float(rng[0]), float(rng[1]))
    return {"route": route,
            "source_crs": None if source_crs is None else str(source_crs),
            "target_crs": None if target_crs is None else str(target_crs),
            "target_epoch": target_epoch,
            "observation_epoch_range": rng,
            "operation": operation, "operation_accuracy_m": operation_accuracy_m,
            "velocity_source": velocity_source,
            "correction": correction, "correction_motion": correction_motion,
            "correction_motion_up": correction_motion_up,
            "correction_motion_removed": bool(correction_motion_removed),
            "correction_motion_up_removed": bool(correction_motion_up_removed),
            "correction_motion_source": correction_motion_source,
            "lidar_epoch_basis": lidar_epoch_basis,
            "reference_epoch": None if reference_epoch is None else float(reference_epoch),
            "up_rate": up_rate,
            "step_events": (step_events if step_events in (None, "unknown")
                            else int(step_events)),
            "velocity_flags": None if velocity_flags is None else {
                k: int(velocity_flags.get(k, velocity_flags.get("n_rows", 0)
                                          if k == "moved" else 0))
                for k in ("n_rows", "moved", "horizontal_spread", "up_spread", "up_epoch",
                          "wide")},
            "step_largest": None if step_largest is None else {
                "text": step_largest["text"],
                "rough_size_mm": step_largest.get("rough_size_mm")}}


def _elapsed_yr(record: dict, elapsed_yr):
    if elapsed_yr is not None:
        return float(elapsed_yr)
    rng, te = record.get("observation_epoch_range"), record.get("target_epoch")
    if rng is None or not isinstance(te, (int, float)):
        return None
    return 0.5 * (rng[0] + rng[1]) - float(te)


def residual_motion_terms(record: dict | None, *, intraplate_velocity_enu=None,
                          rigid_velocity_enu=None, elapsed_yr: float | None = None) -> dict:
    """Coefficient of each motion term left in the points, and the state lines.

    Returns ``{'P', 'R', 'I', 'Mbar', 'state', 'state_rows', 'predicted_m'}``. The
    coefficients are 1 (left once), 0 (removed), -1 (removed twice) or NaN
    (not known). ``state`` is a list of the fixed lines in :data:`STATE`, one
    per condition that holds. The earthquake line is followed by
    ``" (largest: <event>)"`` when the record names one, so match it with
    ``startswith``. A line that holds for only some of the group's
    rows (stations that disagree, heights that the station up rate moved)
    ends with ``"for 12 of 200 points"``, and is left out when it holds for none;
    ``state_rows`` maps each bare line to that row count, or None when it
    holds for the whole group. ``record=None`` means no record exists: every
    coefficient is NaN and the state is the undeclared line.

    ``predicted_m`` is the size of each term that is left, in meters east,
    north and up, when velocities are given (m/yr): ``intraplate_velocity_enu``
    for ``I`` and ``Mbar``, ``rigid_velocity_enu`` for ``R``. The elapsed time
    is the middle of ``observation_epoch_range`` minus a numeric
    ``target_epoch``, or ``elapsed_yr`` (required for the rigid, static and
    none routes, whose record holds no single interval: the time since the
    reference epoch, or between two passes). Without them it is None.
    """
    nan = float("nan")
    if record is None:
        return {"P": nan, "R": nan, "I": nan, "Mbar": nan, "state": [STATE["undeclared"]],
                "state_rows": {STATE["undeclared"]: None}, "predicted_m": None}
    route = record["route"]
    motion = record.get("correction_motion", "none")
    corrected = record.get("correction") is not None
    p = 0 if corrected else 1
    r = 1 if route in ("static", "none") else 0
    i = 0 if route == "observed" else 1
    mbar = 0
    removed = bool(record.get("correction_motion_removed"))
    if corrected and motion == "crossing_average" and not removed:
        mbar = -1
    elif corrected and motion == "unknown":
        i, mbar = nan, nan

    flags = record.get("velocity_flags") or {}
    n_rows = flags.get("n_rows", 0)
    # None: no counts, so a line is for the whole group
    moved = flags.get("moved", flags.get("n_rows"))
    state = []
    rows: dict = {}

    def add(line, k=None, shown=None):
        """One line, for ``k`` of the group's rows (None: all). No line for zero rows."""
        shown = shown or line       # the bare line is the key; the printed one may say more
        if k is None or (n_rows and k >= n_rows):
            rows[line] = None
            state.append(shown)
        elif k > 0:
            rows[line] = k
            state.append(f"{shown} for {k:,} of {n_rows:,} points")

    if r:
        add(STATE["plate_static" if route == "static" else "plate_none"])
    if corrected and motion == "unknown":
        add(STATE["unknown"])
    elif mbar == -1:
        add(STATE["counted_twice" if i == 0 else "partly_removed"])
        if record.get("off_reference_plate"):
            add(STATE["other_plate"])
    elif not r:
        add(STATE["ok" if i == 0 else "not_removed"])
    if (corrected and route == "observed" and record.get("up_rate") == "applied"
            and record.get("correction_motion_up", motion) == "crossing_average"
            and not record.get("correction_motion_up_removed")
            and (motion == "none" or removed)):
        # east and north are right once; up is not known to be, on the rows whose heights the
        # station up rate moved
        add(STATE["up_in_correction"], moved)
    if (corrected and route == "observed" and record.get("up_rate") == "applied"
            and record.get("correction_motion_up", motion) == "unknown" and motion != "unknown"):
        add(STATE["up_unknown"], moved)
    if record.get("lidar_epoch_basis") == "assumed":
        te = record.get("target_epoch")
        if not isinstance(te, (int, float)):
            te = record.get("reference_epoch")
        epoch = f"{te:g}" if isinstance(te, (int, float)) else "an unstated epoch"
        add(STATE["epoch_assumed"].format(epoch=epoch))
    if record.get("lidar_epoch_basis") == "unknown":
        add(STATE["epoch_unknown"])
    if p:
        add(STATE["pointing"])
    steps = record.get("step_events")
    part = []       # lines that may hold for only some of the group's rows
    if route == "observed" and record.get("up_rate") == "not_applied":
        part.append(("up_not_applied", moved))
    if steps == "unknown":
        part.append(("steps_unknown", moved))
    elif (steps or 0) > 0:
        part.append(("steps", moved))
    part += [("spread_h", flags.get("horizontal_spread", 0)),
             ("spread_u", flags.get("up_spread", 0)),
             ("up_epoch", flags.get("up_epoch", 0)),
             ("wide", flags.get("wide", 0))]
    for key, k in part:
        line, shown = STATE[key], None
        if key == "steps" and record.get("step_largest"):
            shown = f"{line} (largest: {record['step_largest']['text']})"
        add(line, k, shown)

    predicted = None
    dt = _elapsed_yr(record, elapsed_yr)
    if dt is not None and (intraplate_velocity_enu is not None or rigid_velocity_enu is not None):
        predicted = {}

        def term(coef, vel):
            if vel is None or (isinstance(coef, float) and math.isnan(coef)) or coef == 0:
                return None
            return tuple(coef * float(v) * dt for v in vel)

        predicted["I"] = term(i, intraplate_velocity_enu)
        predicted["Mbar"] = term(mbar, intraplate_velocity_enu)
        predicted["R"] = term(r, rigid_velocity_enu)
        predicted["elapsed_yr"] = dt
    return {"P": p, "R": r, "I": i, "Mbar": mbar, "state": state, "state_rows": rows,
            "predicted_m": predicted}


def summarize_motion_states(groups) -> list[str]:
    """State lines for several groups of points, each line once with its count.

    ``groups`` is a list of ``(record, n_points)``; a group with no record is
    passed as ``(None, n)``. A line that holds for every point carries no
    count; any other reads ``"<line> for 1,204 of 9,876 points"``. The
    earthquake line names the largest event of any group, once. Lines keep
    the order in which they first appear. No group with points is left out; a
    group of zero points adds nothing, and no groups gives no lines.
    """
    groups = [(rec, int(n)) for rec, n in groups]
    if any(n < 0 for _, n in groups):
        raise ValueError("a group's point count is negative")
    groups = [(rec, n) for rec, n in groups if n > 0]
    total = sum(n for _, n in groups)
    counts: dict[str, int] = {}
    largest = None      # the largest earthquake named by any group that carries the line
    for rec, n in groups:
        rows = residual_motion_terms(rec)["state_rows"]
        for line, k in rows.items():
            counts[line] = counts.get(line, 0) + (n if k is None else min(k, n))
        big = (rec or {}).get("step_largest")
        if big and STATE["steps"] in rows:
            largest = _larger_step(largest, big)
    out = []
    for line, n in counts.items():
        if line == STATE["steps"] and largest:
            line = f"{line} (largest: {largest['text']})"
        out.append(line if n == total else f"{line} for {n:,} of {total:,} points")
    return out


def _larger_step(a: dict | None, b: dict | None) -> dict | None:
    """The larger of two named earthquakes; a known size ranks above an unknown one."""
    if a is None or b is None:
        return a if b is None else b

    def size(d):
        v = d.get("rough_size_mm")
        return -1.0 if v is None or v != v else float(v)
    return b if size(b) > size(a) else a
