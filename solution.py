## Student Name:
## Student ID:

"""
Task A: Appointment Timeslot Recommender (Stub)

In this lab, you will design and implement an Appointment Slot Recommender using an LLM assistant
as your primary programming collaborator.

You are asked to implement a Python module that recommends available meeting slots within a
defined working window.

The system must:
  • Accept working hours (start and end time).
  • Accept a list of existing busy intervals.
  • Accept a required meeting duration.
  • Accept an optional buffer time between meetings.
  • Optionally restrict suggestions to a candidate time window.
  • Return chronologically ordered appointment slots that satisfy all constraints.

The system must ensure that:
  • Suggested slots fall within working hours.
  • Suggested slots do not overlap busy intervals.
  • Buffer time is respected when evaluating availability.
  • Output ordering is deterministic under identical inputs.

The module must preserve the following invariants:
  • Returned slots must be at least as long as the required duration.
  • No returned slot may violate buffer constraints.
  • The returned list must reflect the current system state.

The system must correctly handle non-trivial scenarios such as:
  • Adjacent busy intervals.
  • Very small gaps between meetings.
  • Buffers eliminating otherwise valid availability.
  • Overlapping or unsorted busy intervals.
  • A meeting duration longer than any available gap.
  • No availability within the working window.

Output:
  The output consists of the next N valid appointment suggestions in chronological order.
  Behavior must be deterministic under ties (if any).

See the lab handout for full requirements.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, time
from typing import List, Optional, Tuple


# ---------------- Data Models ----------------

@dataclass(frozen=True)
class TimeWindow:
    """
    A daily time window.
    Assumption (unless stated otherwise in handout): non-wrapping window where start < end.
    """
    start: time
    end: time


@dataclass(frozen=True)
class BusyInterval:
    """
    A busy interval on the given day.
    Invariant: start < end
    """
    start: time
    end: time


@dataclass(frozen=True)
class Slot:
    """
    A recommended appointment slot.

    start_time is a time-of-day within the working window.
    Deterministic ordering: sort by start_time ascending.
    """
    start_time: time


class InfeasibleSchedule(Exception):
    """Raised when no valid slots can be produced (if required by handout)."""
    pass


# ---------------- Helpers ----------------

def _to_dt(day: date, t: time) -> datetime:
    return datetime.combine(day, t)


def _merge_intervals(intervals: List[tuple]) -> List[tuple]:
    """
    intervals: List[(start_dt, end_dt)] assumed start < end
    returns merged, sorted, non-overlapping intervals
    """
    if not intervals:
        return []

    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]

    for cur_start, cur_end in intervals[1:]:
        prev_start, prev_end = merged[-1]

        # merge if overlapping OR adjacent (closed intervals requirement)
        if cur_start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, cur_end))
        else:
            merged.append((cur_start, cur_end))

    return merged

# ---------------- Core Function ----------------

def suggest_slots(
    day: date,
    working_hours: TimeWindow,
    busy_intervals: List[BusyInterval],
    duration: timedelta,
    n: int,
    buffer: timedelta = timedelta(0),
    candidate_window: Optional[TimeWindow] = None
) -> List[Slot]:
    """
    Suggest up to the next n valid appointment slots (start times) for the given day.

    Args:
        day: the calendar day for which to suggest slots.
        working_hours: the allowed working window for meetings (start < end).
        busy_intervals: list of busy time intervals (may be overlapping / unsorted).
        duration: required meeting length (must be > 0).
        n: maximum number of slot suggestions to return (n >= 0).
        buffer: optional buffer time required between meetings (buffer >= 0).
        candidate_window: optional extra restriction on suggestions (must lie within this window too).

    Returns:
        A list of Slot objects, sorted by start_time ascending, deterministic under identical inputs.
        If no suitable time slots are available, return an empty list.

    Notes:
        - Suggested slots must fall within working_hours (and candidate_window if provided).
        - Suggested slots must not overlap busy_intervals, considering buffer time.
        - You are free to choose internal representation; inputs use time-of-day.
        - See lab handout for required slot granularity (e.g., 5-min/15-min steps), if any.
    """
    # ---- Early exits (C5, EC6, EC7) ----
    if n <= 0 or duration <= timedelta(0):
        return []

    wh_start = _to_dt(day, working_hours.start)
    wh_end = _to_dt(day, working_hours.end)

    if wh_start >= wh_end:
        return []

    if duration > (wh_end - wh_start):
        return []

    # ---- Apply candidate window BEFORE computing gaps (requirement 4) ----
    if candidate_window:
        cw_start = _to_dt(day, candidate_window.start)
        cw_end = _to_dt(day, candidate_window.end)

        # intersect working hours with candidate window
        wh_start = max(wh_start, cw_start)
        wh_end = min(wh_end, cw_end)

        if wh_start >= wh_end:
            return []

    # ---- Normalize busy intervals (C4, C7) ----
    expanded = []
    for b in busy_intervals:
        b_start = _to_dt(day, b.start) - buffer
        b_end = _to_dt(day, b.end) + buffer

        # clip to working window to reduce noise
        if b_end <= wh_start or b_start >= wh_end:
            continue

        b_start = max(b_start, wh_start)
        b_end = min(b_end, wh_end)

        if b_start < b_end:
            expanded.append((b_start, b_end))

    merged_busy = _merge_intervals(expanded)

    # ---- Compute free gaps ----
    free_gaps = []

    cursor = wh_start

    for b_start, b_end in merged_busy:
        if cursor < b_start:
            free_gaps.append((cursor, b_start))
        cursor = max(cursor, b_end)

    if cursor < wh_end:
        free_gaps.append((cursor, wh_end))

    # ---- Generate sliding slots (1-minute granularity) ----
    slots = []

    for gap_start, gap_end in free_gaps:
        gap_len = gap_end - gap_start

        if gap_len < duration:
            continue

        latest_start = gap_end - duration
        current = gap_start

        while current <= latest_start:
            slots.append(Slot(start_time=current.time()))
            if len(slots) >= n:
                return slots
            current += timedelta(minutes=1)

    return slots