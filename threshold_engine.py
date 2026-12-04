# NOTE FOR PAPER-2 v18:
# This module remains the numerical PDP/PV/STi and candidate-generation reference.
# Its legacy 4:2:3 winner is NOT used as the final v18 STa decision;
# stress_threshold_pipeline.py re-evaluates the exported candidates using the
# minimum-Low-support + class-balanced operational rule.

from __future__ import annotations
import math
import numpy as np
import pandas as pd

# Exact Paper-3 F1 threshold-engine constants.
AUTO_ADJUST_PV_IF_NO_CROSSING = True
PV_RESCUE_STEP = 0.05
PV_RESCUE_MAX_FRACTION_TOWARD_SH = 0.50
USE_MULTIPLE_STI_CANDIDATES = True
MIN_ALIGNED_BOOTSTRAP_CROSSINGS = 5
FINAL_STA_LINEAR_W_SH = 4.0
FINAL_STA_LINEAR_W_NO = 2.0
FINAL_STA_LINEAR_W_BO = 3.0


def interpolate_crossing(x1, x2, y1, y2, pv):
    if np.isclose(y1, y2):
        return (x1 + x2) / 2.0
    frac = (pv - y1) / (y2 - y1)
    return x1 + frac * (x2 - x1)


def find_tail_crossing(x, y, pv, direction):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 2:
        return None

    if direction == "lower":
        if y[0] >= pv:
            return None
        for i in range(len(x) - 1):
            if y[i] <= pv and y[i + 1] > pv:
                return float(
                    interpolate_crossing(
                        x[i], x[i + 1], y[i], y[i + 1], pv
                    )
                )
        return None

    if direction == "upper":
        if y[-1] >= pv:
            return None
        for i in range(len(x) - 2, -1, -1):
            if y[i] > pv and y[i + 1] <= pv:
                return float(
                    interpolate_crossing(
                        x[i], x[i + 1], y[i], y[i + 1], pv
                    )
                )
        return None

    raise ValueError(direction)


def find_all_crossings(
    x,
    y,
    pv,
):
    """Return ALL intersections of a PDP curve with PV."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 2:
        return []

    diff = y - float(pv)
    crossings = []

    for i in range(len(x) - 1):
        d1 = diff[i]
        d2 = diff[i + 1]

        if not np.isfinite(d1) or not np.isfinite(d2):
            continue

        if np.isclose(d1, 0.0):
            crossings.append(float(x[i]))

        if d1 * d2 < 0:
            den = d2 - d1
            if np.isclose(den, 0.0):
                continue

            t = -d1 / den
            if 0.0 <= t <= 1.0:
                crossings.append(
                    float(x[i] + t * (x[i + 1] - x[i]))
                )

    if np.isclose(diff[-1], 0.0):
        crossings.append(float(x[-1]))

    if len(crossings) == 0:
        return []

    return (
        np.unique(
            np.round(
                np.asarray(crossings, dtype=float),
                10,
            )
        )
        .astype(float)
        .tolist()
    )


def classify_mean_pdp_crossing_direction(
    x,
    y,
    pv,
    crossing,
):
    """
    Classify ONE PDP/PV crossing by the stress side it defines.

    lower:
        PDP is below PV immediately to the LEFT of the crossing and
        above PV immediately to the RIGHT.

    upper:
        PDP is above PV immediately to the LEFT of the crossing and
        below PV immediately to the RIGHT.

    This makes lower/upper STi candidates crossing-specific instead of
    allowing the same crossing to be selected for both directions.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    pv = float(pv)
    crossing = float(crossing)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 2:
        return None

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    # Use a very small feature-axis offset around the crossing and
    # linearly interpolate the PDP on either side.
    span = float(np.nanmax(x) - np.nanmin(x))
    if (not np.isfinite(span)) or span <= 0:
        return None

    eps = max(span * 1e-7, 1e-10)
    left_x = max(float(np.nanmin(x)), crossing - eps)
    right_x = min(float(np.nanmax(x)), crossing + eps)

    left_y = float(np.interp(left_x, x, y))
    right_y = float(np.interp(right_x, x, y))

    tol = max(1e-10, 1e-9 * max(1.0, abs(pv)))

    left_sign = np.sign(left_y - pv) if abs(left_y - pv) > tol else 0.0
    right_sign = np.sign(right_y - pv) if abs(right_y - pv) > tol else 0.0

    # If the tiny offset lands numerically on a flat/equal segment,
    # search outward for the nearest non-zero sign on each side.
    if left_sign == 0 or right_sign == 0:
        d = y - pv
        idx = int(np.searchsorted(x, crossing, side="left"))

        if left_sign == 0:
            for j in range(min(idx - 1, len(d) - 1), -1, -1):
                if np.isfinite(d[j]) and abs(d[j]) > tol:
                    left_sign = np.sign(d[j])
                    break

        if right_sign == 0:
            for j in range(max(idx, 0), len(d)):
                if np.isfinite(d[j]) and abs(d[j]) > tol:
                    right_sign = np.sign(d[j])
                    break

    if left_sign < 0 and right_sign > 0:
        return "lower"

    if left_sign > 0 and right_sign < 0:
        return "upper"

    return None


def _tail_stress_flags(
    x,
    y,
    pv,
):
    """
    Return lower/upper OUTER-tail stress flags for one mean PDP.

    IMPORTANT
    ---------
    Direction is determined by the actual terminal state of the PDP
    inside the observed feature range, not by the median of a wide
    10%-tail window.

    Why:
    A valid upper-tail crossing can occur late in the feature range.
    In that case, most of the last 10% of grid points may still lie
    above PV even though the PDP has genuinely crossed below PV near
    the high-feature boundary. Using a wide tail median would then
    incorrectly miss the upper stress direction.

    Therefore:
      lower stress -> left endpoint of mean PDP is below PV
      upper stress -> right endpoint of mean PDP is below PV

    A small 3-point terminal median is saved only as a diagnostic;
    it does NOT override the endpoint state.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    pv = float(pv)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 2:
        return {
            "lower": False,
            "upper": False,
            "Lower_Tail_PDP": np.nan,
            "Upper_Tail_PDP": np.nan,
            "Lower_Terminal_Median": np.nan,
            "Upper_Terminal_Median": np.nan,
        }

    order = np.argsort(x)
    y = y[order]

    tol = max(
        1e-10,
        1e-9 * max(1.0, abs(pv)),
    )

    lower_endpoint = float(y[0])
    upper_endpoint = float(y[-1])

    n_terminal = min(
        len(y),
        max(2, min(3, len(y))),
    )

    lower_terminal_median = float(
        np.nanmedian(y[:n_terminal])
    )

    upper_terminal_median = float(
        np.nanmedian(y[-n_terminal:])
    )

    return {
        "lower": bool(
            np.isfinite(lower_endpoint)
            and lower_endpoint < pv - tol
        ),
        "upper": bool(
            np.isfinite(upper_endpoint)
            and upper_endpoint < pv - tol
        ),

        # Keep these established field names for downstream tables,
        # but they now report the actual terminal PDP values.
        "Lower_Tail_PDP": lower_endpoint,
        "Upper_Tail_PDP": upper_endpoint,

        # Additional diagnostics.
        "Lower_Terminal_Median": lower_terminal_median,
        "Upper_Terminal_Median": upper_terminal_median,
    }


def filter_crossings_by_direction(
    crossings,
    x,
    y,
    pv,
    direction,
    require_outer_tail=True,
):
    """
    Return ALL crossings compatible with the requested stress direction.

    By default, the requested OUTER tail must also be stressed. This is
    the normal threshold mode. For an OFS feature with an interior-only
    PDP stress pocket, ``require_outer_tail=False`` keeps crossing-defined
    candidates even when neither endpoint is stress-side. Those candidates
    are then compared by density-based Auto-STa performance and only ONE
    direction is retained for the fixed signature.

    lower crossing: PDP below PV on the left and above PV on the right.
    upper crossing: PDP above PV on the left and below PV on the right.

    Downstream code derives an STa for EACH retained STi and selects the
    STi+STa pair with the best final Sh/No/Bo separation.
    """
    if direction not in {"lower", "upper"}:
        raise ValueError(direction)

    if require_outer_tail:
        tail_flags = _tail_stress_flags(x=x, y=y, pv=pv)
        if not tail_flags[direction]:
            return []

    arr = np.asarray(crossings, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return []

    arr = np.sort(np.unique(np.round(arr, 10)))
    directional = []

    for crossing in arr:
        cdir = classify_mean_pdp_crossing_direction(
            x=x,
            y=y,
            pv=pv,
            crossing=float(crossing),
        )
        if cdir == direction:
            directional.append(float(crossing))

    if directional:
        return (
            np.sort(np.unique(np.round(np.asarray(directional), 10)))
            .astype(float)
            .tolist()
        )

    # Fallback for very flat/step-like PDPs where local sign
    # classification becomes numerically ambiguous.
    direct = find_tail_crossing(x=x, y=y, pv=pv, direction=direction)
    if direct is not None and np.isfinite(direct):
        return [float(direct)]

    return []


def pick_nearest_crossing(
    candidates,
    reference,
):
    if candidates is None or len(candidates) == 0:
        return None

    arr = np.asarray(candidates, dtype=float)
    arr = arr[np.isfinite(arr)]

    if len(arr) == 0:
        return None

    idx = int(np.argmin(np.abs(arr - float(reference))))
    return float(arr[idx])


def _mean_pdp_has_crossing(
    x_raw,
    mean_curve,
    pv,
):
    """True when the supplied PV has any sampled mean-PDP intersection."""
    crossings = find_all_crossings(
        x=x_raw,
        y=mean_curve,
        pv=float(pv),
    )

    return len(crossings) > 0


def _mean_pdp_directional_crossing_info(
    x_raw,
    mean_curve,
    pv,
):
    """
    Return all mean-PDP/PV intersections and the VALID local stress
    directions they define.

    A tangential touch is not a valid directional crossing because the PDP
    remains on the same side of PV on both sides of the contact point.
    """
    crossings = find_all_crossings(
        x=x_raw,
        y=mean_curve,
        pv=float(pv),
    )

    directions = []

    for crossing in crossings:
        cdir = classify_mean_pdp_crossing_direction(
            x=x_raw,
            y=mean_curve,
            pv=float(pv),
            crossing=float(crossing),
        )

        if cdir in {"lower", "upper"} and cdir not in directions:
            directions.append(cdir)

    directions = [d for d in ["lower", "upper"] if d in directions]

    return crossings, directions


def resolve_feature_pv_for_crossing(
    x_raw,
    mean_curve,
    original_pv,
    sh_yield_mean,
):
    """
    Resolve the feature-specific PV BEFORE STi detection.

    Primary rule
    ------------
    Keep the original PV when it already produces at least one VALID
    directional crossing.

    Fixed-step rescue
    -----------------
    Otherwise move PV toward the Sh-yield mean in fixed increments of
    ``PV_RESCUE_STEP`` (0.05 by default) and stop at the FIRST stepped PV
    producing at least one valid lower/upper directional crossing.

    The search cannot reach or pass the midpoint from the original No-mean PV
    to the Sh-yield mean. Thus the rescued PV remains closer to the No mean
    than to the Sh mean.

    ``PV_Adjustment_Alpha`` is retained only as a backward-compatible
    diagnostic fraction. It is NOT used to search for the rescued PV.
    """

    original_pv = float(original_pv)
    sh_yield_mean = float(sh_yield_mean)
    mean_curve = np.asarray(mean_curve, dtype=float)

    finite_curve = mean_curve[np.isfinite(mean_curve)]

    if len(finite_curve) == 0:
        return {
            "Original_PV": original_pv,
            "Sh_Yield_Mean": sh_yield_mean,
            "PV_Used": original_pv,
            "PV_Adjusted": False,
            "PV_Adjustment_Alpha": np.nan,
            "PV_Adjustment_Signed": 0.0,
            "PV_Adjustment_Absolute": 0.0,
            "Original_PV_Has_Crossing": False,
            "PV_Used_Has_Crossing": False,
            "Original_PV_Has_Any_Intersection": False,
            "PV_Used_Has_Any_Intersection": False,
            "PV_Rescue_Step": float(PV_RESCUE_STEP),
            "PV_Rescue_N_Steps": 0,
            "PV_Valid_Directions": "",
            "PV_Adjustment_Status": "NO_FINITE_MEAN_PDP",
        }

    original_any = _mean_pdp_has_crossing(
        x_raw=x_raw,
        mean_curve=mean_curve,
        pv=original_pv,
    )

    _original_crossings, original_dirs = _mean_pdp_directional_crossing_info(
        x_raw=x_raw,
        mean_curve=mean_curve,
        pv=original_pv,
    )

    # Original PV is accepted only for a REAL directional crossing, not merely
    # a tangential contact with the PDP.
    if len(original_dirs) > 0:
        return {
            "Original_PV": original_pv,
            "Sh_Yield_Mean": sh_yield_mean,
            "PV_Used": original_pv,
            "PV_Adjusted": False,
            "PV_Adjustment_Alpha": 0.0,
            "PV_Adjustment_Signed": 0.0,
            "PV_Adjustment_Absolute": 0.0,
            "Original_PV_Has_Crossing": True,
            "PV_Used_Has_Crossing": True,
            "Original_PV_Has_Any_Intersection": bool(original_any),
            "PV_Used_Has_Any_Intersection": bool(original_any),
            "PV_Rescue_Step": float(PV_RESCUE_STEP),
            "PV_Rescue_N_Steps": 0,
            "PV_Valid_Directions": "; ".join(original_dirs),
            "PV_Adjustment_Status": "ORIGINAL_PV_VALID_DIRECTIONAL_CROSSING",
        }

    if not AUTO_ADJUST_PV_IF_NO_CROSSING:
        return {
            "Original_PV": original_pv,
            "Sh_Yield_Mean": sh_yield_mean,
            "PV_Used": original_pv,
            "PV_Adjusted": False,
            "PV_Adjustment_Alpha": np.nan,
            "PV_Adjustment_Signed": 0.0,
            "PV_Adjustment_Absolute": 0.0,
            "Original_PV_Has_Crossing": False,
            "PV_Used_Has_Crossing": False,
            "Original_PV_Has_Any_Intersection": bool(original_any),
            "PV_Used_Has_Any_Intersection": bool(original_any),
            "PV_Rescue_Step": float(PV_RESCUE_STEP),
            "PV_Rescue_N_Steps": 0,
            "PV_Valid_Directions": "",
            "PV_Adjustment_Status": "PV_RESCUE_DISABLED",
        }

    if (
        not np.isfinite(sh_yield_mean)
        or np.isclose(sh_yield_mean, original_pv)
    ):
        return {
            "Original_PV": original_pv,
            "Sh_Yield_Mean": sh_yield_mean,
            "PV_Used": original_pv,
            "PV_Adjusted": False,
            "PV_Adjustment_Alpha": np.nan,
            "PV_Adjustment_Signed": 0.0,
            "PV_Adjustment_Absolute": 0.0,
            "Original_PV_Has_Crossing": False,
            "PV_Used_Has_Crossing": False,
            "Original_PV_Has_Any_Intersection": bool(original_any),
            "PV_Used_Has_Any_Intersection": bool(original_any),
            "PV_Rescue_Step": float(PV_RESCUE_STEP),
            "PV_Rescue_N_Steps": 0,
            "PV_Valid_Directions": "",
            "PV_Adjustment_Status": "NO_VALID_SH_YIELD_LEVEL_FOR_PV_RESCUE",
        }

    step = abs(float(PV_RESCUE_STEP))

    if (not np.isfinite(step)) or step <= 0.0:
        raise ValueError("PV_RESCUE_STEP must be a positive finite number.")

    max_fraction = float(PV_RESCUE_MAX_FRACTION_TOWARD_SH)

    if not (0.0 < max_fraction <= 0.5):
        raise ValueError(
            "PV_RESCUE_MAX_FRACTION_TOWARD_SH must be in (0, 0.5]."
        )

    delta = sh_yield_mean - original_pv
    move_sign = 1.0 if delta > 0 else -1.0
    total_distance = abs(delta)

    # Fixed-step search. We deliberately do NOT evaluate a fractional final
    # step at the midpoint: the user-defined rescue grid is exactly 0.05.
    n_steps = 0
    last_fraction = np.nan
    last_pv = original_pv
    last_any = bool(original_any)

    while True:
        n_steps += 1
        pv_try = original_pv + move_sign * step * n_steps
        fraction_toward_sh = abs(pv_try - original_pv) / total_distance

        # Preserve the original guardrail: rescued PV must remain strictly
        # closer to No than to Sh, so do not reach/pass the midpoint.
        if fraction_toward_sh >= max_fraction:
            break

        last_fraction = float(fraction_toward_sh)
        last_pv = float(pv_try)

        any_intersection = _mean_pdp_has_crossing(
            x_raw=x_raw,
            mean_curve=mean_curve,
            pv=pv_try,
        )

        _crossings, valid_dirs = _mean_pdp_directional_crossing_info(
            x_raw=x_raw,
            mean_curve=mean_curve,
            pv=pv_try,
        )

        last_any = bool(any_intersection)

        if len(valid_dirs) > 0:
            signed_shift = float(pv_try - original_pv)

            return {
                "Original_PV": original_pv,
                "Sh_Yield_Mean": sh_yield_mean,
                "PV_Used": float(pv_try),
                "PV_Adjusted": True,
                "PV_Adjustment_Alpha": float(fraction_toward_sh),
                "PV_Adjustment_Signed": signed_shift,
                "PV_Adjustment_Absolute": abs(signed_shift),
                "Original_PV_Has_Crossing": False,
                "PV_Used_Has_Crossing": True,
                "Original_PV_Has_Any_Intersection": bool(original_any),
                "PV_Used_Has_Any_Intersection": bool(any_intersection),
                "PV_Rescue_Step": step,
                "PV_Rescue_N_Steps": int(n_steps),
                "PV_Valid_Directions": "; ".join(valid_dirs),
                "PV_Adjustment_Status": (
                    "AUTO_ADJUSTED_TOWARD_SH_FIXED_STEP_FIRST_DIRECTIONAL_CROSSING"
                ),
            }

        # Hard safety against malformed numeric inputs. Under the midpoint rule
        # this should never be approached in real data.
        if n_steps > 100000:
            raise RuntimeError("PV fixed-step rescue exceeded 100000 iterations.")

    return {
        "Original_PV": original_pv,
        "Sh_Yield_Mean": sh_yield_mean,
        "PV_Used": original_pv,
        "PV_Adjusted": False,
        "PV_Adjustment_Alpha": (
            float(last_fraction) if np.isfinite(last_fraction) else np.nan
        ),
        "PV_Adjustment_Signed": 0.0,
        "PV_Adjustment_Absolute": 0.0,
        "Original_PV_Has_Crossing": False,
        "PV_Used_Has_Crossing": False,
        "Original_PV_Has_Any_Intersection": bool(original_any),
        "PV_Used_Has_Any_Intersection": bool(last_any),
        "PV_Rescue_Step": step,
        "PV_Rescue_N_Steps": int(max(0, n_steps - 1)),
        "PV_Valid_Directions": "",
        "PV_Adjustment_Status": (
            "NO_VALID_DIRECTIONAL_CROSSING_ON_FIXED_STEP_GRID_BEFORE_MIDPOINT"
        ),
    }


def class_hit_rate(
    training_raw,
    class_col,
    feature,
    threshold,
    direction,
    class_name,
):
    values = (
        training_raw.loc[
            training_raw[class_col].astype(str) == class_name,
            feature,
        ]
        .dropna()
        .astype(float)
        .to_numpy()
    )

    if len(values) == 0:
        return np.nan

    if direction == "lower":
        return float(np.mean(values <= threshold))

    if direction == "upper":
        return float(np.mean(values >= threshold))

    raise ValueError(direction)


def evaluate_threshold_candidate(
    training_raw,
    class_col,
    feature,
    threshold,
    direction,
    sti,
):
    """
    Diagnostic class-hit statistics for one threshold.

    Score is kept for compatibility, but automatic STa selection
    is performed with the explicit three-criterion Utopia method.
    """

    sh = class_hit_rate(
        training_raw,
        class_col,
        feature,
        threshold,
        direction,
        "Sh",
    )

    no = class_hit_rate(
        training_raw,
        class_col,
        feature,
        threshold,
        direction,
        "No",
    )

    bo = class_hit_rate(
        training_raw,
        class_col,
        feature,
        threshold,
        direction,
        "Bo",
    )

    if (
        np.isfinite(sh)
        and
        np.isfinite(no)
        and
        np.isfinite(bo)
    ):
        sh_no_separation = (
            sh
            - no
        )

        balanced_3class_score = (
            sh
            + (
                1.0
                - no
            )
            + (
                1.0
                - bo
            )
        ) / 3.0

    else:
        sh_no_separation = np.nan
        balanced_3class_score = np.nan

    return {
        "Candidate":
            float(
                threshold
            ),

        "Sh_Hit":
            sh,

        "No_Hit":
            no,

        "Bo_Hit":
            bo,

        "ShNo_Separation":
            sh_no_separation,

        "Balanced_3Class_Score":
            balanced_3class_score,

        # Compatibility field used by some downstream summaries.
        "Score":
            balanced_3class_score,

        "Distance_From_STi":
            abs(
                float(
                    threshold
                )
                - float(
                    sti
                )
            ),
    }


def _normalize_benefit(
    values,
):
    """
    Min-max normalize a BENEFIT criterion to 0..1.

    Higher raw value = better.

    If all valid candidates are identical on one criterion,
    every valid candidate receives 1.0 so that this criterion
    does not artificially favor any threshold.
    """

    arr = np.asarray(
        values,
        dtype=float,
    )

    out = np.full(
        arr.shape,
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(
        arr
    )

    if valid.sum() == 0:
        return out

    lo = float(
        np.nanmin(
            arr[
                valid
            ]
        )
    )

    hi = float(
        np.nanmax(
            arr[
                valid
            ]
        )
    )

    if np.isclose(
        hi,
        lo,
    ):
        out[
            valid
        ] = 1.0

    else:
        out[
            valid
        ] = (
            arr[
                valid
            ]
            - lo
        ) / (
            hi
            - lo
        )

    return out


def refine_selected_sta_with_linear_423(
    selected_sti_candidate_df,
    direction,
):
    """
    Final Auto-STa refinement AFTER STi has already been selected.

    IMPORTANT
    ---------
    This function cannot change STi.

    Procedure
    ---------
    1) If Sh-positive candidates exist, remove candidates with
       Sh_Hit = 0.

    2) Collapse thresholds producing exactly the same Sh / No / Bo
       classification:
           upper stress -> retain the larger threshold
           lower stress -> retain the smaller threshold

    3) Build the Pareto front:
           maximize Sh_Hit
           minimize No_Hit
           minimize Bo_Hit

    4) Select the final STa by maximizing the SAME fixed score for
       every crop-country-feature case:

           Linear_4_2_3 =
               4 * Sh_Hit
               - 2 * No_Hit
               - 3 * Bo_Hit

       Thus:
           Sh detection > Bo exclusion > No exclusion.

    5) Tie-breakers:
           higher Sh_Hit
           lower Bo_Hit
           lower No_Hit
           smaller distance from STi
           smaller numeric Candidate

    Manual STa is never used.
    """

    if (
        selected_sti_candidate_df is None
        or selected_sti_candidate_df.empty
    ):
        return (
            None,
            pd.DataFrame(),
        )

    df = (
        selected_sti_candidate_df
        .copy()
        .reset_index(drop=True)
    )

    required = [
        "Candidate",
        "Sh_Hit",
        "No_Hit",
        "Bo_Hit",
        "Distance_From_STi",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Final STa Linear 4:2:3 refinement is missing columns: "
            f"{missing}"
        )

    # ========================================================
    # BASIC DIAGNOSTICS
    # ========================================================

    df["No_Correct"] = (
        1.0
        - df["No_Hit"].astype(float)
    )

    df["Bo_Correct"] = (
        1.0
        - df["Bo_Hit"].astype(float)
    )

    df["ShNo_Separation"] = (
        df["Sh_Hit"].astype(float)
        - df["No_Hit"].astype(float)
    )

    # Kept only as a compatibility / diagnostic field.
    df["Final_Balanced_Class_Utility"] = (
        df["Sh_Hit"].astype(float)
        + df["No_Correct"].astype(float)
        + df["Bo_Correct"].astype(float)
    ) / 3.0

    df["Final_Linear_4_2_3_Score"] = (
        FINAL_STA_LINEAR_W_SH
        * df["Sh_Hit"].astype(float)
        -
        FINAL_STA_LINEAR_W_NO
        * df["No_Hit"].astype(float)
        -
        FINAL_STA_LINEAR_W_BO
        * df["Bo_Hit"].astype(float)
    )

    valid = df[
        df["Sh_Hit"].notna()
        &
        df["No_Hit"].notna()
        &
        df["Bo_Hit"].notna()
        &
        df["Final_Linear_4_2_3_Score"].notna()
    ].copy()

    if valid.empty:
        return (
            None,
            df,
        )

    # ========================================================
    # 1) REMOVE Sh_Hit = 0 IF Sh-POSITIVE CANDIDATES EXIST
    # ========================================================

    positive_sh = valid[
        valid["Sh_Hit"].astype(float) > 0.0
    ].copy()

    if not positive_sh.empty:
        valid = positive_sh

    # ========================================================
    # 2) COLLAPSE CLASSIFICATION-EQUIVALENT THRESHOLDS
    # ========================================================

    valid["_Sh_key"] = np.round(
        valid["Sh_Hit"].astype(float),
        12,
    )

    valid["_No_key"] = np.round(
        valid["No_Hit"].astype(float),
        12,
    )

    valid["_Bo_key"] = np.round(
        valid["Bo_Hit"].astype(float),
        12,
    )

    plateau_rows = []

    for _, group in valid.groupby(
        [
            "_Sh_key",
            "_No_key",
            "_Bo_key",
        ],
        sort=False,
        dropna=False,
    ):

        if direction == "upper":

            chosen_idx = (
                group["Candidate"]
                .astype(float)
                .idxmax()
            )

        elif direction == "lower":

            chosen_idx = (
                group["Candidate"]
                .astype(float)
                .idxmin()
            )

        else:
            raise ValueError(
                f"Unknown direction: {direction}"
            )

        plateau_rows.append(
            valid.loc[chosen_idx]
        )

    reduced = (
        pd.DataFrame(plateau_rows)
        .reset_index(drop=True)
    )

    # ========================================================
    # 3) PARETO FRONT
    #
    # Better means:
    #   higher Sh_Hit
    #   lower No_Hit
    #   lower Bo_Hit
    # ========================================================

    pareto_flags = []

    for i, row_i in reduced.iterrows():

        dominated = False

        for j, row_j in reduced.iterrows():

            if i == j:
                continue

            at_least_as_good = (
                float(row_j["Sh_Hit"])
                >= float(row_i["Sh_Hit"])
                and
                float(row_j["No_Hit"])
                <= float(row_i["No_Hit"])
                and
                float(row_j["Bo_Hit"])
                <= float(row_i["Bo_Hit"])
            )

            strictly_better = (
                float(row_j["Sh_Hit"])
                > float(row_i["Sh_Hit"])
                or
                float(row_j["No_Hit"])
                < float(row_i["No_Hit"])
                or
                float(row_j["Bo_Hit"])
                < float(row_i["Bo_Hit"])
            )

            if (
                at_least_as_good
                and strictly_better
            ):
                dominated = True
                break

        pareto_flags.append(
            not dominated
        )

    reduced["Pareto_Efficient_Final_STa"] = (
        pareto_flags
    )

    pareto = reduced[
        reduced["Pareto_Efficient_Final_STa"]
    ].copy()

    if pareto.empty:
        pareto = reduced.copy()

    # ========================================================
    # 4) GLOBAL LINEAR 4:2:3 SELECTOR
    # ========================================================

    pareto["Final_Linear_4_2_3_Score"] = (
        FINAL_STA_LINEAR_W_SH
        * pareto["Sh_Hit"].astype(float)
        -
        FINAL_STA_LINEAR_W_NO
        * pareto["No_Hit"].astype(float)
        -
        FINAL_STA_LINEAR_W_BO
        * pareto["Bo_Hit"].astype(float)
    )

    ranked = (
        pareto
        .sort_values(
            [
                "Final_Linear_4_2_3_Score",
                "Sh_Hit",
                "Bo_Hit",
                "No_Hit",
                "Distance_From_STi",
                "Candidate",
            ],
            ascending=[
                False,  # larger Linear 4:2:3 score
                False,  # more Sh detection
                True,   # less Bo contamination
                True,   # less No contamination
                True,   # closer to STi
                True,
            ],
        )
        .reset_index(drop=True)
    )

    selected = (
        ranked.iloc[0]
        .to_dict()
    )

    selected_candidate = float(
        selected["Candidate"]
    )

    # ========================================================
    # SAVE DIAGNOSTICS BACK TO COMPLETE CANDIDATE TABLE
    # ========================================================

    df["Pareto_Efficient_Final_STa"] = False

    # Score is defined for every candidate, not just the Pareto front.
    df["Final_Linear_4_2_3_Score"] = (
        FINAL_STA_LINEAR_W_SH
        * df["Sh_Hit"].astype(float)
        -
        FINAL_STA_LINEAR_W_NO
        * df["No_Hit"].astype(float)
        -
        FINAL_STA_LINEAR_W_BO
        * df["Bo_Hit"].astype(float)
    )

    for _, row in pareto.iterrows():

        mask = np.isclose(
            df["Candidate"].astype(float),
            float(row["Candidate"]),
        )

        df.loc[
            mask,
            "Pareto_Efficient_Final_STa",
        ] = True

    df[
        "Selected_Final_STa_Linear_4_2_3"
    ] = np.isclose(
        df["Candidate"].astype(float),
        selected_candidate,
    )

    return (
        selected,
        df,
    )




def _operational_half_round(value):
    """Paper-2 operational discretization used only for Auto-STa candidates."""
    if value is None or not np.isfinite(value):
        return np.nan
    value = float(value)
    base = math.floor(value)
    frac = value - base
    if frac < 0.25:
        return float(base)
    if frac < 0.75:
        return float(base) + 0.5
    return float(base + 1)


def _operational_half_round_array(values):
    arr = np.asarray(values, dtype=float)
    return np.asarray([_operational_half_round(v) for v in arr], dtype=float)

def _sta_candidate_step(feature):
    """Grid step (feature units) for STa candidates, chosen by indicator unit.

    config.STA_CANDIDATE_GRID_STEP_BY_UNIT, e.g. {"day": 0.5, "mm": 1.0};
    units not listed use config.STA_CANDIDATE_GRID_DEFAULT_STEP (0.5)."""
    try:
        import config as _cfg
    except Exception:  # engine used stand-alone
        return 0.5
    steps = getattr(_cfg, "STA_CANDIDATE_GRID_STEP_BY_UNIT", {}) or {}
    default = float(getattr(_cfg, "STA_CANDIDATE_GRID_DEFAULT_STEP", 0.5))
    overrides = getattr(_cfg, "FEATURE_UNIT_OVERRIDES", {}) or {}
    f = str(feature)
    if f in overrides:
        unit = str(overrides[f])
    else:
        fl = f.lower()
        if any(k in fl for k in ["cdd", "cwd", "cfd", "ccd", "csu", "csd", "r10", "r20", "days"]):
            unit = "day"
        elif any(k in fl for k in ["rx1", "rx5", "precip", "prcp", "ppt", "rain"]):
            unit = "mm"
        elif any(k in fl for k in ["tx", "tn", "tmean", "tmax", "tmin", "temp"]):
            unit = "°C"
        else:
            unit = None
    return float(steps.get(unit, default))


def _sta_candidate_mode():
    try:
        import config as _cfg
        return str(getattr(_cfg, "STA_CANDIDATE_MODE", "GRID")).upper()
    except Exception:
        return "GRID"


def _grid_candidates(effective_min, effective_max, sti, step):
    """Every multiple of `step` inside [effective_min, effective_max] (inward rounding).

    Every threshold that is admissible inside the directional STi interval is
    represented, so no admissible operational rule is missed because no year
    happens to sit exactly on it (e.g. WhF CDD_8: 10-11 were never evaluated)."""
    tol = 1e-9
    lo = math.ceil(float(effective_min) / step - tol) * step
    hi = math.floor(float(effective_max) / step + tol) * step
    sti_grid = _sti_grid_value(sti, step)
    if hi + tol < lo:
        # Range narrower than one grid step (e.g. mm step 1): nearest grid value
        # to STi that does not leave the displayed margin, else STi rounded.
        inside = [v for v in (math.floor(float(sti) / step) * step, math.ceil(float(sti) / step) * step)
                  if float(effective_min) - tol <= v <= float(effective_max) + tol]
        return np.asarray([min(inside, key=lambda v: abs(v - float(sti)))] if inside
                          else [_operational_half_round(float(sti))], dtype=float)
    n = int(round((hi - lo) / step)) + 1
    grid = np.round(lo + step * np.arange(n), 10)
    if _include_sti_grid_value() and lo - tol <= sti_grid <= hi + tol:
        # STa = STi (zero margin) is always admissible. Its grid value can lie
        # just outside the unrounded interval end (e.g. STi 8.45 -> 8.5 for a
        # lower-side rule) and would otherwise be lost to a sub-step difference.
        grid = np.unique(np.round(np.append(grid, sti_grid), 10))
    return grid


def _displayed_margin(direction, sti, ci_lower, ci_upper):
    """Allowed STa range = the margin band drawn in the figures:
    lower side [round(STi) - round(M), round(STi)], upper side
    [round(STi), round(STi) + round(M)], with M the bootstrap half-width and
    the 0.5 rounding used everywhere for display and voting."""
    sti_d = _operational_half_round(float(sti))
    if direction == "lower":
        hw = max(0.0, float(sti) - float(ci_lower)) if ci_lower is not None and np.isfinite(ci_lower) else 0.0
        return sti_d - abs(_operational_half_round(hw)), sti_d
    hw = max(0.0, float(ci_upper) - float(sti)) if ci_upper is not None and np.isfinite(ci_upper) else 0.0
    return sti_d, sti_d + abs(_operational_half_round(hw))


def _sti_grid_value(sti, step):
    """STi on the operational grid: the same 0.5 rounding as the rest of the
    pipeline for step 0.5; nearest multiple of the step otherwise."""
    if abs(float(step) - 0.5) < 1e-12:
        return float(_operational_half_round(float(sti)))
    return float(math.floor(float(sti) / step + 0.5) * step)


def _include_sti_grid_value():
    try:
        import config as _cfg
        return bool(getattr(_cfg, "STA_INCLUDE_STI_GRID_VALUE", True))
    except Exception:
        return True


def derive_conservative_sta(
    training_raw,
    class_col,
    feature,
    direction,
    sti,
    ci_lower,
    ci_upper,
):
    """
    Automatic density-guided STa using a three-criterion Utopia point.

    For every candidate threshold inside the DIRECTIONAL STi
    uncertainty interval:

      C1) Sh proximity
          minimize |candidate - median(Sh)|

      C2) Bo distance
          maximize |candidate - median(Bo)|

      C3) Sh-No separation
          maximize Sh_hit_rate - No_hit_rate

    C1, C2 and C3 are independently min-max scaled to 0..1 and
    receive equal weight. The threshold with the minimum Euclidean
    distance to the ideal point (1,1,1) is selected.

    The candidate range is constrained ONLY by the directional
    STi bootstrap interval. No hard Sh median / Q25 / Q75 bound is used.

    Manual STa is NEVER used here.
    """

    # --------------------------------------------------------
    # Directional STi uncertainty interval
    # --------------------------------------------------------

    if direction == "lower":

        search_min = min(
            float(
                ci_lower
            ),
            float(
                sti
            ),
        )

        search_max = float(
            sti
        )

    elif direction == "upper":

        search_min = float(
            sti
        )

        search_max = max(
            float(
                ci_upper
            ),
            float(
                sti
            ),
        )

    else:
        raise ValueError(
            direction
        )

    # --------------------------------------------------------
    # Class observations
    # --------------------------------------------------------

    def get_class_values(
        class_name,
    ):
        return (
            training_raw.loc[
                training_raw[
                    class_col
                ].astype(str)
                == class_name,
                feature,
            ]
            .dropna()
            .astype(float)
            .to_numpy()
        )

    # Paper-2 operational change: STa is derived on the same 0.5 feature grid
    # that is displayed and later used for threshold voting.
    sh_values = _operational_half_round_array(get_class_values(
        "Sh"
    ))
    no_values = _operational_half_round_array(get_class_values(
        "No"
    ))
    bo_values = _operational_half_round_array(get_class_values(
        "Bo"
    ))

    if (
        len(
            sh_values
        ) == 0
        or
        len(
            no_values
        ) == 0
        or
        len(
            bo_values
        ) == 0
    ):
        return (
            _operational_half_round(sti),
            "STa_EQUALS_STi_MISSING_CLASS_OBSERVATIONS",
            pd.DataFrame(),
        )

    sh_median = float(
        np.median(
            sh_values
        )
    )

    bo_median = float(
        np.median(
            bo_values
        )
    )

    # --------------------------------------------------------
    # STa candidate range = ONLY STi + directional bootstrap margin
    #
    # No Sh-median / Q25 / Q75 hard boundary is applied.
    # --------------------------------------------------------

    effective_min = float(
        search_min
    )

    effective_max = float(
        search_max
    )

    guardrail_applied = False

    # --------------------------------------------------------
    # Candidate thresholds
    #
    # Candidate values come from observations inside the valid
    # directional interval, plus STi / interval endpoints /
    # Sh median when allowed.
    # --------------------------------------------------------

    observed = _operational_half_round_array(
        training_raw[feature].dropna().astype(float).to_numpy()
    )

    observed = observed[
        (
            observed
            >= effective_min
        )
        &
        (
            observed
            <= effective_max
        )
    ]

    explicit_points = [
        _operational_half_round(effective_min),
        _operational_half_round(float(sti)),
        _operational_half_round(effective_max),
    ]

    # Keep the Sh median only as an ordinary candidate when it lies
    # inside the STi-bootstrap interval. It does NOT constrain the range.
    if (
        sh_median
        >= effective_min
        and
        sh_median
        <= effective_max
    ):
        explicit_points.append(
            _operational_half_round(sh_median)
        )

    candidates = np.unique(
        _operational_half_round_array(
            np.concatenate(
                [
                    observed,
                    np.asarray(explicit_points, dtype=float),
                ]
            )
        )
    )
    # After discretization, keep only operational candidates that still lie
    # inside the original directional STi uncertainty interval.
    candidates = candidates[(candidates >= effective_min) & (candidates <= effective_max)]
    if len(candidates) == 0:
        candidates = np.asarray([_operational_half_round(sti)], dtype=float)

    # Paper-2 revision: evaluate the full operational grid inside the interval
    # (STA_CANDIDATE_MODE = "GRID"; step 0.5 for day-based and 1 for mm-based
    # indicators by default). "OBSERVED" keeps the original candidate set above
    # (observed values + STi + interval ends + Sh median) for reproducibility.
    if _sta_candidate_mode() == "GRID":
        # Hard limit: the margin exactly as plotted (rounded STi +/- rounded M).
        _lo, _hi = _displayed_margin(direction, sti, ci_lower, ci_upper)
        candidates = _grid_candidates(_lo, _hi, sti, _sta_candidate_step(feature))

    # --------------------------------------------------------
    # Raw candidate criteria
    # --------------------------------------------------------

    rows = []

    for candidate in candidates:

        evaluation = (
            evaluate_threshold_candidate(
                training_raw=
                    training_raw,
                class_col=
                    class_col,
                feature=
                    feature,
                threshold=
                    candidate,
                direction=
                    direction,
                sti=
                    sti,
            )
        )

        rows.append({
            **evaluation,

            "Sh_Median":
                sh_median,

            "Bo_Median":
                bo_median,

            "Distance_to_Sh_Median":
                abs(
                    float(
                        candidate
                    )
                    - sh_median
                ),

            "Distance_to_Bo_Median":
                abs(
                    float(
                        candidate
                    )
                    - bo_median
                ),

            "Guardrail_Applied":
                guardrail_applied,

            "Effective_Search_Min":
                effective_min,

            "Effective_Search_Max":
                effective_max,
        })

    candidate_df = pd.DataFrame(
        rows
    )

    candidate_df = candidate_df[
        (
            candidate_df[
                "ShNo_Separation"
            ].notna()
        )
        &
        (
            candidate_df[
                "Distance_to_Sh_Median"
            ].notna()
        )
        &
        (
            candidate_df[
                "Distance_to_Bo_Median"
            ].notna()
        )
    ].copy()

    if candidate_df.empty:
        return (
            float(
                sti
            ),
            "STa_EQUALS_STi_NO_VALID_UTOPIA_CANDIDATES",
            candidate_df,
        )

    # --------------------------------------------------------
    # Convert each objective to a 0..1 BENEFIT criterion.
    # --------------------------------------------------------

    # C1: closer to Sh median = better.
    candidate_df[
        "C1_Sh_Proximity"
    ] = _normalize_benefit(
        -candidate_df[
            "Distance_to_Sh_Median"
        ].to_numpy(
            dtype=float
        )
    )

    # C2: farther from Bo median = better.
    candidate_df[
        "C2_Bo_Distance"
    ] = _normalize_benefit(
        candidate_df[
            "Distance_to_Bo_Median"
        ].to_numpy(
            dtype=float
        )
    )

    # C3: stronger separation of Sh from No = better.
    candidate_df[
        "C3_ShNo_Separation"
    ] = _normalize_benefit(
        candidate_df[
            "ShNo_Separation"
        ].to_numpy(
            dtype=float
        )
    )

    # Equal-weight Euclidean distance to ideal (1,1,1).
    candidate_df[
        "Utopia_Distance"
    ] = np.sqrt(
        (
            (
                1.0
                - candidate_df[
                    "C1_Sh_Proximity"
                ]
            ) ** 2
            +
            (
                1.0
                - candidate_df[
                    "C2_Bo_Distance"
                ]
            ) ** 2
            +
            (
                1.0
                - candidate_df[
                    "C3_ShNo_Separation"
                ]
            ) ** 2
        )
        / 3.0
    )

    candidate_df[
        "Selected_Auto_STa"
    ] = False

    ranked = (
        candidate_df
        .sort_values(
            [
                "Utopia_Distance",
                "C3_ShNo_Separation",
                "C1_Sh_Proximity",
                "C2_Bo_Distance",
                "Distance_From_STi",
                "Candidate",
            ],
            ascending=[
                True,
                False,
                False,
                False,
                True,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    selected_candidate = float(
        ranked.iloc[
            0
        ][
            "Candidate"
        ]
    )

    candidate_df.loc[
        np.isclose(
            candidate_df[
                "Candidate"
            ].astype(float),
            selected_candidate,
        ),
        "Selected_Auto_STa",
    ] = True

    return (
        selected_candidate,
        "UTOPIA_SH_NEAR_BO_FAR_SH_NO_SEPARATION",
        candidate_df,
    )


def derive_best_multi_crossing_threshold(
    training_raw,
    class_col,
    feature,
    direction,
    x_raw,
    mean_curve,
    curves_raw,
    pv,
    require_outer_tail=True,
):
    """
    Evaluate every mean-PDP/PV crossing as a possible STi.

    For each STi:
      - align bootstrap crossings to it by nearest distance;
      - derive its own uncertainty interval;
      - select Auto-STa with the 3-criterion Utopia method.

    If multiple STi candidates exist, every same-direction crossing
    is retained. Each crossing derives its own FINAL Auto-STa with
    Pareto + Linear 4:2:3, and the STi+STa pairs are compared using
    the same Sh/No/Bo objectives and final Linear 4:2:3 score.

    Bootstrap support is used only as a tie-breaker.

    Manual STa is never passed to this function.
    """

    all_mean_crossings = find_all_crossings(
        x=x_raw,
        y=mean_curve,
        pv=pv,
    )

    # IMPORTANT: each lower/upper rule may only use crossings that
    # actually define that stress direction. This prevents the same
    # crossing from being selected for both lower and upper STi.
    mean_crossings = filter_crossings_by_direction(
        crossings=all_mean_crossings,
        x=x_raw,
        y=mean_curve,
        pv=pv,
        direction=direction,
        require_outer_tail=require_outer_tail,
    )

    if not USE_MULTIPLE_STI_CANDIDATES:

        one = find_tail_crossing(
            x_raw,
            mean_curve,
            pv,
            direction,
        )

        mean_crossings = (
            []
            if one is None
            else [
                float(
                    one
                )
            ]
        )

    if len(
        mean_crossings
    ) == 0:
        return (
            None,
            pd.DataFrame(),
            pd.DataFrame(),
        )

    candidate_rows = []
    sta_detail_tables = []

    all_crossings_text = "; ".join(
        f"{float(v):.10g}"
        for v
        in mean_crossings
    )

    for candidate_index, sti in enumerate(
        mean_crossings,
        start=1,
    ):

        aligned = []

        for b in range(
            curves_raw.shape[
                0
            ]
        ):

            boot_candidates_all = (
                find_all_crossings(
                    x=x_raw,
                    y=curves_raw[
                        b
                    ],
                    pv=pv,
                )
            )

            boot_candidates = filter_crossings_by_direction(
                crossings=boot_candidates_all,
                x=x_raw,
                y=curves_raw[b],
                pv=pv,
                direction=direction,
                require_outer_tail=require_outer_tail,
            )

            picked = (
                pick_nearest_crossing(
                    candidates=
                        boot_candidates,
                    reference=
                        sti,
                )
            )

            if (
                picked is not None
                and
                np.isfinite(
                    picked
                )
            ):
                aligned.append(
                    float(
                        picked
                    )
                )

        aligned = np.asarray(
            aligned,
            dtype=float,
        )

        n_valid = int(
            len(
                aligned
            )
        )

        support = (
            n_valid
            / curves_raw.shape[
                0
            ]
        )

        if (
            n_valid
            >= MIN_ALIGNED_BOOTSTRAP_CROSSINGS
        ):

            ci_lower = float(
                np.quantile(
                    aligned,
                    0.025,
                )
            )

            ci_upper = float(
                np.quantile(
                    aligned,
                    0.975,
                )
            )

            bootstrap_interval_status = (
                "ALIGNED_BOOTSTRAP_INTERVAL"
            )

        else:

            ci_lower = float(
                sti
            )

            ci_upper = float(
                sti
            )

            bootstrap_interval_status = (
                "INSUFFICIENT_ALIGNED_BOOTSTRAPS_FALLBACK_TO_STi"
            )

        (
            sta,
            sta_reason,
            candidate_df,
        ) = derive_conservative_sta(
            training_raw=
                training_raw,
            class_col=
                class_col,
            feature=
                feature,
            direction=
                direction,
            sti=
                float(
                    sti
                ),
            ci_lower=
                ci_lower,
            ci_upper=
                ci_upper,
        )

        # Evaluate THIS STi with the same final Auto-STa rule used in
        # the published signature: Pareto + Linear 4:2:3.
        final_sta_row_for_sti = None

        if candidate_df is not None and not candidate_df.empty:
            (
                final_sta_row_for_sti,
                candidate_df_linear,
            ) = refine_selected_sta_with_linear_423(
                selected_sti_candidate_df=candidate_df,
                direction=direction,
            )

            if final_sta_row_for_sti is not None:
                sta = float(final_sta_row_for_sti["Candidate"])
                sta_reason = "FINAL_PARETO_LINEAR_4_2_3_PER_STi"
                candidate_df = candidate_df_linear.copy()
                candidate_df["Selected_Auto_STa"] = np.isclose(
                    candidate_df["Candidate"].astype(float),
                    float(sta),
                )

        sti_eval = (
            evaluate_threshold_candidate(
                training_raw=
                    training_raw,
                class_col=
                    class_col,
                feature=
                    feature,
                threshold=
                    float(
                        sti
                    ),
                direction=
                    direction,
                sti=
                    float(
                        sti
                    ),
            )
        )

        auto_eval = (
            evaluate_threshold_candidate(
                training_raw=
                    training_raw,
                class_col=
                    class_col,
                feature=
                    feature,
                threshold=
                    float(
                        sta
                    ),
                direction=
                    direction,
                sti=
                    float(
                        sti
                    ),
            )
        )

        # Auto-STa Utopia diagnostics for this STi.
        if (
            not candidate_df.empty
            and
            "Selected_Auto_STa"
            in candidate_df.columns
            and
            candidate_df[
                "Selected_Auto_STa"
            ].astype(bool).any()
        ):

            auto_row = (
                candidate_df.loc[
                    candidate_df[
                        "Selected_Auto_STa"
                    ].astype(bool)
                ]
                .iloc[0]
            )

            sh_median = float(
                auto_row[
                    "Sh_Median"
                ]
            )

            bo_median = float(
                auto_row[
                    "Bo_Median"
                ]
            )

            distance_to_sh = float(
                auto_row[
                    "Distance_to_Sh_Median"
                ]
            )

            distance_to_bo = float(
                auto_row[
                    "Distance_to_Bo_Median"
                ]
            )

            sh_no_separation = float(
                auto_row[
                    "ShNo_Separation"
                ]
            )

            local_utopia_distance = float(
                auto_row[
                    "Utopia_Distance"
                ]
            )

        else:

            sh_median = np.nan
            bo_median = np.nan
            distance_to_sh = np.nan
            distance_to_bo = np.nan
            sh_no_separation = np.nan
            local_utopia_distance = np.nan

        directional_margin = (
            abs(
                float(
                    sti
                )
                - ci_lower
            )
            if direction
            == "lower"
            else
            abs(
                ci_upper
                - float(
                    sti
                )
            )
        )

        if final_sta_row_for_sti is not None:
            final_linear_score = float(
                final_sta_row_for_sti.get(
                    "Final_Linear_4_2_3_Score",
                    np.nan,
                )
            )
            final_sta_distance_from_sti = float(
                final_sta_row_for_sti.get(
                    "Distance_From_STi",
                    abs(float(sta) - float(sti)),
                )
            )
        else:
            final_linear_score = (
                FINAL_STA_LINEAR_W_SH * float(auto_eval["Sh_Hit"])
                - FINAL_STA_LINEAR_W_NO * float(auto_eval["No_Hit"])
                - FINAL_STA_LINEAR_W_BO * float(auto_eval["Bo_Hit"])
            )
            final_sta_distance_from_sti = abs(float(sta) - float(sti))

        candidate_rows.append({
            "Feature":
                feature,

            "Direction":
                direction,

            "STi_Candidate_Index":
                candidate_index,

            "N_Mean_PDP_Crossings":
                len(
                    mean_crossings
                ),

            "All_Mean_PDP_Crossings":
                all_crossings_text,

            "STi_Candidate":
                float(
                    sti
                ),

            "CI_Lower":
                ci_lower,

            "CI_Upper":
                ci_upper,

            "Directional_Margin":
                directional_margin,

            "Bootstrap_N_Valid":
                n_valid,

            "Bootstrap_Support":
                support,

            "Bootstrap_Interval_Status":
                bootstrap_interval_status,

            "Auto_STa_Candidate":
                float(
                    sta
                ),

            "Auto_STa_Selection":
                sta_reason,

            "STi_Sh_Hit":
                sti_eval[
                    "Sh_Hit"
                ],

            "STi_No_Hit":
                sti_eval[
                    "No_Hit"
                ],

            "STi_Bo_Hit":
                sti_eval[
                    "Bo_Hit"
                ],

            "STi_Separation_Score":
                sti_eval[
                    "Score"
                ],

            "Auto_STa_Sh_Hit":
                auto_eval[
                    "Sh_Hit"
                ],

            "Auto_STa_No_Hit":
                auto_eval[
                    "No_Hit"
                ],

            "Auto_STa_Bo_Hit":
                auto_eval[
                    "Bo_Hit"
                ],

            "Auto_STa_Separation_Score":
                auto_eval[
                    "Score"
                ],

            "Auto_STa_Final_Linear_4_2_3_Score":
                final_linear_score,

            "Auto_STa_Distance_From_STi":
                final_sta_distance_from_sti,

            "Auto_STa_ShNo_Separation":
                sh_no_separation,

            "Auto_STa_Distance_to_Sh_Median":
                distance_to_sh,

            "Auto_STa_Distance_to_Bo_Median":
                distance_to_bo,

            "Auto_STa_Local_Utopia_Distance":
                local_utopia_distance,

            "Sh_Median":
                sh_median,

            "Bo_Median":
                bo_median,
        })

        if not candidate_df.empty:

            detail = candidate_df.copy()

            detail.insert(
                0,
                "STi_Candidate_Index",
                candidate_index,
            )

            detail.insert(
                1,
                "STi_Candidate",
                float(
                    sti
                ),
            )

            detail.insert(
                2,
                "STi_Candidate_CI_Lower",
                ci_lower,
            )

            detail.insert(
                3,
                "STi_Candidate_CI_Upper",
                ci_upper,
            )

            detail.insert(
                4,
                "STi_Candidate_Bootstrap_Support",
                support,
            )

            sta_detail_tables.append(
                detail
            )

    candidate_table = pd.DataFrame(
        candidate_rows
    )

    # --------------------------------------------------------
    # Select among multiple STi+STa pairs by the FINAL STa outcome.
    #
    # Every same-direction crossing is an STi candidate. Each has
    # already generated its own final STa using Pareto + Linear 4:2:3.
    # We first remove dominated STi+STa pairs (maximize Sh_Hit,
    # minimize No_Hit and Bo_Hit), then select the pair with the
    # highest final Linear 4:2:3 score.
    # --------------------------------------------------------

    candidate_table["STi_C1_Sh_Proximity"] = np.nan
    candidate_table["STi_C2_Bo_Distance"] = np.nan
    candidate_table["STi_C3_ShNo_Separation"] = np.nan
    candidate_table["STi_Selection_Utopia_Distance"] = np.nan
    candidate_table["STi_Pareto_Efficient_Final_STa"] = False
    candidate_table["STi_Selection_Method"] = "PARETO_FINAL_STa_LINEAR_4_2_3"

    # Keep the old three-criterion values as diagnostics only.
    diag_valid = candidate_table[
        candidate_table["Auto_STa_Distance_to_Sh_Median"].notna()
        & candidate_table["Auto_STa_Distance_to_Bo_Median"].notna()
        & candidate_table["Auto_STa_ShNo_Separation"].notna()
    ].copy()

    if not diag_valid.empty:
        diag_valid["STi_C1_Sh_Proximity"] = _normalize_benefit(
            -diag_valid["Auto_STa_Distance_to_Sh_Median"].to_numpy(float)
        )
        diag_valid["STi_C2_Bo_Distance"] = _normalize_benefit(
            diag_valid["Auto_STa_Distance_to_Bo_Median"].to_numpy(float)
        )
        diag_valid["STi_C3_ShNo_Separation"] = _normalize_benefit(
            diag_valid["Auto_STa_ShNo_Separation"].to_numpy(float)
        )
        diag_valid["STi_Selection_Utopia_Distance"] = np.sqrt(
            (
                (1.0 - diag_valid["STi_C1_Sh_Proximity"]) ** 2
                + (1.0 - diag_valid["STi_C2_Bo_Distance"]) ** 2
                + (1.0 - diag_valid["STi_C3_ShNo_Separation"]) ** 2
            ) / 3.0
        )
        for col in [
            "STi_C1_Sh_Proximity",
            "STi_C2_Bo_Distance",
            "STi_C3_ShNo_Separation",
            "STi_Selection_Utopia_Distance",
        ]:
            mapping = dict(zip(
                diag_valid["STi_Candidate_Index"].astype(int),
                diag_valid[col],
            ))
            candidate_table[col] = candidate_table["STi_Candidate_Index"].astype(int).map(mapping)

    valid = candidate_table[
        candidate_table["Auto_STa_Final_Linear_4_2_3_Score"].notna()
        & candidate_table["Auto_STa_Sh_Hit"].notna()
        & candidate_table["Auto_STa_No_Hit"].notna()
        & candidate_table["Auto_STa_Bo_Hit"].notna()
    ].copy()

    if not valid.empty:
        pareto_flags = []
        for i, a in valid.iterrows():
            dominated = False
            for j, b in valid.iterrows():
                if i == j:
                    continue
                at_least_as_good = (
                    float(b["Auto_STa_Sh_Hit"]) >= float(a["Auto_STa_Sh_Hit"])
                    and float(b["Auto_STa_No_Hit"]) <= float(a["Auto_STa_No_Hit"])
                    and float(b["Auto_STa_Bo_Hit"]) <= float(a["Auto_STa_Bo_Hit"])
                )
                strictly_better = (
                    float(b["Auto_STa_Sh_Hit"]) > float(a["Auto_STa_Sh_Hit"])
                    or float(b["Auto_STa_No_Hit"]) < float(a["Auto_STa_No_Hit"])
                    or float(b["Auto_STa_Bo_Hit"]) < float(a["Auto_STa_Bo_Hit"])
                )
                if at_least_as_good and strictly_better:
                    dominated = True
                    break
            pareto_flags.append(not dominated)

        valid["STi_Pareto_Efficient_Final_STa"] = pareto_flags
        pareto = valid.loc[valid["STi_Pareto_Efficient_Final_STa"]].copy()
        if pareto.empty:
            pareto = valid.copy()

        pareto_idx = set(pareto["STi_Candidate_Index"].astype(int).tolist())
        candidate_table["STi_Pareto_Efficient_Final_STa"] = (
            candidate_table["STi_Candidate_Index"].astype(int).isin(pareto_idx)
        )

        ranked = pareto.sort_values(
            [
                "Auto_STa_Final_Linear_4_2_3_Score",
                "Auto_STa_Sh_Hit",
                "Auto_STa_Bo_Hit",
                "Auto_STa_No_Hit",
                "Bootstrap_Support",
                "Auto_STa_Distance_From_STi",
                "STi_Candidate_Index",
            ],
            ascending=[False, False, True, True, False, True, True],
        ).reset_index(drop=True)

        selected_index = int(ranked.iloc[0]["STi_Candidate_Index"])
    else:
        ranked = candidate_table.sort_values(
            ["Bootstrap_Support", "STi_Candidate_Index"],
            ascending=[False, True],
        ).reset_index(drop=True)
        selected_index = int(ranked.iloc[0]["STi_Candidate_Index"])

    candidate_table[
        "Selected_Automatically"
    ] = (
        candidate_table[
            "STi_Candidate_Index"
        ].astype(int)
        == selected_index
    )

    candidate_table[
        "Selection_Uses_Manual_STa"
    ] = False

    selected = (
        candidate_table.loc[
            candidate_table[
                "Selected_Automatically"
            ]
        ]
        .iloc[0]
        .to_dict()
    )

    if sta_detail_tables:

        sta_details = pd.concat(
            sta_detail_tables,
            ignore_index=True,
        )

        sta_details[
            "Selected_STi_Candidate"
        ] = (
            sta_details[
                "STi_Candidate_Index"
            ].astype(int)
            == selected_index
        )

        # ====================================================
        # FINAL STa REFINEMENT
        #
        # STi has ALREADY been selected above by the ORIGINAL
        # uploaded-code logic. Nothing below can change STi.
        # ====================================================

        selected_sti_candidates = (
            sta_details.loc[
                sta_details[
                    "STi_Candidate_Index"
                ].astype(int)
                == int(
                    selected_index
                )
            ]
            .copy()
        )

        (
            final_sta_row,
            final_sta_candidates,
        ) = refine_selected_sta_with_linear_423(
            selected_sti_candidates,
            direction=direction,
        )

        if (
            final_sta_row
            is not None
        ):

            # Final STa only. STi / CI / support remain exactly
            # those selected by the original multi-STi logic.
            selected[
                "Auto_STa_Candidate"
            ] = float(
                final_sta_row[
                    "Candidate"
                ]
            )

            selected[
                "Auto_STa_Selection"
            ] = (
                "FINAL_PARETO_LINEAR_4_2_3"
            )

            selected[
                "Auto_STa_Sh_Hit"
            ] = float(
                final_sta_row[
                    "Sh_Hit"
                ]
            )

            selected[
                "Auto_STa_No_Hit"
            ] = float(
                final_sta_row[
                    "No_Hit"
                ]
            )

            selected[
                "Auto_STa_Bo_Hit"
            ] = float(
                final_sta_row[
                    "Bo_Hit"
                ]
            )

            selected[
                "Auto_STa_ShNo_Separation"
            ] = float(
                final_sta_row[
                    "ShNo_Separation"
                ]
            )

            # Compatibility diagnostic retained from the earlier code.
            selected[
                "Auto_STa_Separation_Score"
            ] = float(
                final_sta_row[
                    "Final_Balanced_Class_Utility"
                ]
            )

            # NEW: actual criterion used for FINAL STa selection.
            selected[
                "Auto_STa_Final_Linear_4_2_3_Score"
            ] = float(
                final_sta_row[
                    "Final_Linear_4_2_3_Score"
                ]
            )

            # Preserve these existing diagnostics if available.
            if (
                "Distance_to_Sh_Median"
                in final_sta_row
            ):
                selected[
                    "Auto_STa_Distance_to_Sh_Median"
                ] = float(
                    final_sta_row[
                        "Distance_to_Sh_Median"
                    ]
                )

            if (
                "Distance_to_Bo_Median"
                in final_sta_row
            ):
                selected[
                    "Auto_STa_Distance_to_Bo_Median"
                ] = float(
                    final_sta_row[
                        "Distance_to_Bo_Median"
                    ]
                )

            if (
                "Utopia_Distance"
                in final_sta_row
            ):
                selected[
                    "Auto_STa_Local_Utopia_Distance"
                ] = float(
                    final_sta_row[
                        "Utopia_Distance"
                    ]
                )

            if (
                "Sh_Median"
                in final_sta_row
            ):
                selected[
                    "Sh_Median"
                ] = float(
                    final_sta_row[
                        "Sh_Median"
                    ]
                )

            if (
                "Bo_Median"
                in final_sta_row
            ):
                selected[
                    "Bo_Median"
                ] = float(
                    final_sta_row[
                        "Bo_Median"
                    ]
                )

            # Update the selected STi row in the candidate table
            # so saved diagnostics show the FINAL STa as well.
            selected_mask = (
                candidate_table[
                    "STi_Candidate_Index"
                ].astype(int)
                == int(
                    selected_index
                )
            )

            candidate_table.loc[
                selected_mask,
                "Auto_STa_Candidate",
            ] = selected[
                "Auto_STa_Candidate"
            ]

            candidate_table.loc[
                selected_mask,
                "Auto_STa_Selection",
            ] = selected[
                "Auto_STa_Selection"
            ]

            candidate_table.loc[
                selected_mask,
                "Auto_STa_Sh_Hit",
            ] = selected[
                "Auto_STa_Sh_Hit"
            ]

            candidate_table.loc[
                selected_mask,
                "Auto_STa_No_Hit",
            ] = selected[
                "Auto_STa_No_Hit"
            ]

            candidate_table.loc[
                selected_mask,
                "Auto_STa_Bo_Hit",
            ] = selected[
                "Auto_STa_Bo_Hit"
            ]

            candidate_table.loc[
                selected_mask,
                "Auto_STa_ShNo_Separation",
            ] = selected[
                "Auto_STa_ShNo_Separation"
            ]

            candidate_table.loc[
                selected_mask,
                "Auto_STa_Separation_Score",
            ] = selected[
                "Auto_STa_Separation_Score"
            ]

            candidate_table.loc[
                selected_mask,
                "Auto_STa_Final_Linear_4_2_3_Score",
            ] = selected[
                "Auto_STa_Final_Linear_4_2_3_Score"
            ]

            # Save the refined candidate diagnostics too.
            sta_details[
                "Selected_Final_STa_Linear_4_2_3"
            ] = False

            if (
                not final_sta_candidates.empty
            ):

                chosen_value = float(
                    selected[
                        "Auto_STa_Candidate"
                    ]
                )

                final_mask = (
                    sta_details[
                        "STi_Candidate_Index"
                    ].astype(int)
                    == int(
                        selected_index
                    )
                ) & (
                    np.isclose(
                        sta_details[
                            "Candidate"
                        ].astype(float),
                        chosen_value,
                    )
                )

                sta_details.loc[
                    final_mask,
                    "Selected_Final_STa_Linear_4_2_3",
                ] = True

    else:

        sta_details = pd.DataFrame()

    return (
        selected,
        candidate_table,
        sta_details,
    )


def select_interior_crossing_direction_by_density(
    training_raw,
    class_col,
    feature,
    x_raw,
    mean_curve,
    curves_raw,
    pv,
):
    """
    Fallback for an interior-only PDP stress pocket.

    Every crossing is classified by its local crossing direction. For each
    available direction, all same-direction STi candidates are evaluated by
    ``derive_best_multi_crossing_threshold`` with the outer-tail requirement
    disabled. Each STi gets its own bootstrap interval and Auto-STa. The best
    LOWER-vs-UPPER direction is then chosen using the same final objectives:

        maximize Sh_Hit, minimize No_Hit, minimize Bo_Hit,
        then maximize 4*Sh_Hit - 2*No_Hit - 3*Bo_Hit.

    Exactly ONE direction is returned. This avoids converting an interior
    pocket into an invalid two-sided OR rule while retaining the manual-style
    option to select the boundary that best separates Sh from No/Bo.
    """

    crossings = find_all_crossings(x=x_raw, y=mean_curve, pv=pv)
    crossing_dirs = []
    for crossing in crossings:
        cdir = classify_mean_pdp_crossing_direction(
            x=x_raw,
            y=mean_curve,
            pv=pv,
            crossing=crossing,
        )
        if cdir in {"lower", "upper"}:
            crossing_dirs.append(cdir)

    available_dirs = [
        d for d in ["lower", "upper"]
        if d in set(crossing_dirs)
    ]

    direction_rows = []
    candidate_tables = []

    for direction in available_dirs:
        selected, candidate_table, _sta_details = (
            derive_best_multi_crossing_threshold(
                training_raw=training_raw,
                class_col=class_col,
                feature=feature,
                direction=direction,
                x_raw=x_raw,
                mean_curve=mean_curve,
                curves_raw=curves_raw,
                pv=pv,
                require_outer_tail=False,
            )
        )

        if candidate_table is not None and not candidate_table.empty:
            tmp = candidate_table.copy()
            tmp["Interior_Fallback_Direction"] = direction
            candidate_tables.append(tmp)

        if selected is None:
            continue

        row = dict(selected)
        row["Direction"] = direction
        direction_rows.append(row)

    if len(direction_rows) == 0:
        diagnostics = (
            pd.concat(candidate_tables, ignore_index=True)
            if candidate_tables else pd.DataFrame()
        )
        return [], diagnostics

    options = pd.DataFrame(direction_rows)

    # Pareto screen across the best candidate from each available direction.
    pareto_flags = []
    for i, a in options.iterrows():
        dominated = False
        for j, b in options.iterrows():
            if i == j:
                continue
            at_least_as_good = (
                float(b["Auto_STa_Sh_Hit"]) >= float(a["Auto_STa_Sh_Hit"])
                and float(b["Auto_STa_No_Hit"]) <= float(a["Auto_STa_No_Hit"])
                and float(b["Auto_STa_Bo_Hit"]) <= float(a["Auto_STa_Bo_Hit"])
            )
            strictly_better = (
                float(b["Auto_STa_Sh_Hit"]) > float(a["Auto_STa_Sh_Hit"])
                or float(b["Auto_STa_No_Hit"]) < float(a["Auto_STa_No_Hit"])
                or float(b["Auto_STa_Bo_Hit"]) < float(a["Auto_STa_Bo_Hit"])
            )
            if at_least_as_good and strictly_better:
                dominated = True
                break
        pareto_flags.append(not dominated)

    options["Interior_Direction_Pareto"] = pareto_flags
    pareto = options.loc[options["Interior_Direction_Pareto"]].copy()
    if pareto.empty:
        pareto = options.copy()

    ranked = pareto.sort_values(
        [
            "Auto_STa_Final_Linear_4_2_3_Score",
            "Auto_STa_Sh_Hit",
            "Auto_STa_Bo_Hit",
            "Auto_STa_No_Hit",
            "Bootstrap_Support",
            "Auto_STa_Distance_From_STi",
            "STi_Candidate",
        ],
        ascending=[False, False, True, True, False, True, True],
    ).reset_index(drop=True)

    chosen_direction = str(ranked.iloc[0]["Direction"])
    options["Selected_Interior_Direction"] = (
        options["Direction"].astype(str) == chosen_direction
    )
    options["Interior_Direction_Selection_Method"] = (
        "PARETO_FINAL_STa_LINEAR_4_2_3_ACROSS_CROSSING_DIRECTIONS"
    )

    diagnostics_parts = [options]
    if candidate_tables:
        all_candidates = pd.concat(candidate_tables, ignore_index=True)
        all_candidates["Selected_Interior_Direction"] = (
            all_candidates["Direction"].astype(str) == chosen_direction
        )
        diagnostics_parts.append(all_candidates)

    diagnostics = pd.concat(
        diagnostics_parts,
        ignore_index=True,
        sort=False,
    )

    return [chosen_direction], diagnostics


def screen_two_sided_outer_directions_by_density(
    training_raw,
    class_col,
    feature,
    directions,
    x_raw,
    mean_curve,
    curves_raw,
    pv,
):
    """
    Density-screen a feature whose mean PDP supports BOTH lower and upper
    OUTER-tail stress directions.

    The aim is NOT to force one-sided behavior. Instead:

      1) derive the best STi + Auto-STa for each direction;
      2) if at least one valid direction has Sh_Hit > 0, remove directions
         with Sh_Hit = 0;
      3) Pareto-screen the remaining directions by:
             maximize Sh_Hit,
             minimize No_Hit,
             minimize Bo_Hit;
      4) retain ALL Pareto-efficient directions.

    Consequently, a direction such as an unsupported upper CWD tail can be
    removed, while a genuinely two-sided feature can keep both sides.

    The existing Linear 4:2:3 score is exported as a diagnostic but is not
    used to force a single winner when both directions are non-dominated.
    """

    ordered_dirs = [
        d for d in ["lower", "upper"]
        if d in set(directions)
    ]

    if len(ordered_dirs) < 2:
        return ordered_dirs, pd.DataFrame()

    direction_rows = []
    candidate_tables = []

    for direction in ordered_dirs:
        selected, candidate_table, _sta_details = (
            derive_best_multi_crossing_threshold(
                training_raw=training_raw,
                class_col=class_col,
                feature=feature,
                direction=direction,
                x_raw=x_raw,
                mean_curve=mean_curve,
                curves_raw=curves_raw,
                pv=pv,
                require_outer_tail=True,
            )
        )

        if candidate_table is not None and not candidate_table.empty:
            tmp = candidate_table.copy()
            tmp["Two_Sided_Outer_Direction"] = direction
            tmp["Diagnostic_Level"] = "STI_STA_CANDIDATE"
            candidate_tables.append(tmp)

        if selected is None:
            direction_rows.append({
                "Feature": feature,
                "Direction": direction,
                "Direction_Threshold_Valid": False,
                "Auto_STa_Sh_Hit": np.nan,
                "Auto_STa_No_Hit": np.nan,
                "Auto_STa_Bo_Hit": np.nan,
                "Auto_STa_Final_Linear_4_2_3_Score": np.nan,
                "STi_Candidate": np.nan,
                "Auto_STa_Candidate": np.nan,
                "Bootstrap_Support": np.nan,
            })
            continue

        row = dict(selected)
        row["Feature"] = feature
        row["Direction"] = direction
        row["Direction_Threshold_Valid"] = True
        row["Diagnostic_Level"] = "BEST_DIRECTION_CANDIDATE"
        direction_rows.append(row)

    options = pd.DataFrame(direction_rows)

    valid = options.loc[
        options["Direction_Threshold_Valid"].fillna(False)
    ].copy()

    if valid.empty:
        options["Dropped_Zero_Sh_When_Positive_Alternative"] = False
        options["Outer_Direction_Pareto"] = False
        options["Selected_Outer_Direction"] = False
        options["Outer_Direction_Selection_Method"] = (
            "NO_VALID_DIRECTION_THRESHOLD__ORIGINAL_DIRECTIONS_RETAINED_FOR_DIAGNOSTIC"
        )

        diagnostics_parts = [options]
        if candidate_tables:
            diagnostics_parts.append(
                pd.concat(candidate_tables, ignore_index=True, sort=False)
            )
        diagnostics = pd.concat(diagnostics_parts, ignore_index=True, sort=False)
        return ordered_dirs, diagnostics

    sh_positive_exists = bool(
        (pd.to_numeric(valid["Auto_STa_Sh_Hit"], errors="coerce") > 0).any()
    )

    if sh_positive_exists:
        working = valid.loc[
            pd.to_numeric(valid["Auto_STa_Sh_Hit"], errors="coerce") > 0
        ].copy()
    else:
        working = valid.copy()

    zero_sh_dropped_dirs = set(valid["Direction"]) - set(working["Direction"])

    # Pareto screen across directions. All non-dominated directions are kept.
    pareto_dirs = []

    for i, a in working.iterrows():
        dominated = False

        for j, b in working.iterrows():
            if i == j:
                continue

            a_sh = float(a["Auto_STa_Sh_Hit"])
            a_no = float(a["Auto_STa_No_Hit"])
            a_bo = float(a["Auto_STa_Bo_Hit"])

            b_sh = float(b["Auto_STa_Sh_Hit"])
            b_no = float(b["Auto_STa_No_Hit"])
            b_bo = float(b["Auto_STa_Bo_Hit"])

            at_least_as_good = (
                b_sh >= a_sh
                and b_no <= a_no
                and b_bo <= a_bo
            )

            strictly_better = (
                b_sh > a_sh
                or b_no < a_no
                or b_bo < a_bo
            )

            if at_least_as_good and strictly_better:
                dominated = True
                break

        if not dominated:
            pareto_dirs.append(str(a["Direction"]))

    if len(pareto_dirs) == 0:
        pareto_dirs = working["Direction"].astype(str).tolist()

    selected_dirs = [
        d for d in ordered_dirs
        if d in set(pareto_dirs)
    ]

    options["Dropped_Zero_Sh_When_Positive_Alternative"] = (
        options["Direction"].astype(str).isin(zero_sh_dropped_dirs)
    )
    options["Outer_Direction_Pareto"] = (
        options["Direction"].astype(str).isin(set(pareto_dirs))
    )
    options["Selected_Outer_Direction"] = (
        options["Direction"].astype(str).isin(set(selected_dirs))
    )
    options["Outer_Direction_Selection_Method"] = (
        "ZERO_SH_FILTER_THEN_PARETO_KEEP_ALL_NONDOMINATED_DIRECTIONS"
    )

    diagnostics_parts = [options]

    if candidate_tables:
        all_candidates = pd.concat(
            candidate_tables,
            ignore_index=True,
            sort=False,
        )
        all_candidates["Selected_Outer_Direction"] = (
            all_candidates["Direction"].astype(str).isin(set(selected_dirs))
        )
        diagnostics_parts.append(all_candidates)

    diagnostics = pd.concat(
        diagnostics_parts,
        ignore_index=True,
        sort=False,
    )

    return selected_dirs, diagnostics


def infer_stress_directions_from_mean_pdp(
    mean_curve,
    pv,
    x_raw=None,
):
    """
    Infer only OUTER-TAIL stress directions from the mean PDP.

    A lower direction is accepted only when the low-feature tail is
    below PV and has a valid lower-tail boundary crossing.

    An upper direction is accepted only when the high-feature tail is
    below PV and has a valid upper-tail boundary crossing.

    Therefore:
      - genuinely two-sided tail stress -> ["lower", "upper"]
      - one stressed tail -> one direction only
      - interior-only stress pocket -> []
    """

    y = np.asarray(mean_curve, dtype=float)

    if x_raw is None:
        x = np.arange(len(y), dtype=float)
    else:
        x = np.asarray(x_raw, dtype=float)

    if len(y) < 2 or len(x) != len(y):
        return []

    crossings = find_all_crossings(
        x=x,
        y=y,
        pv=pv,
    )

    directions = []

    for direction in ["lower", "upper"]:
        directional = filter_crossings_by_direction(
            crossings=crossings,
            x=x,
            y=y,
            pv=pv,
            direction=direction,
        )

        if len(directional) > 0:
            directions.append(direction)

    return directions
