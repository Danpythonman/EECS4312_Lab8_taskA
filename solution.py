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



def _to_minutes(t: time) -> int:
    return t.hour * 60 + t.minute


def _to_time(m: int) -> time:
    return time(m // 60, m % 60)


def _merge(intervals):
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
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

    ##################################################################
    # TODO: Implement as per lab handout requirements and constraints.
    ##################################################################

    # ---- Validation ----
    ws = _to_minutes(working_hours.start)
    we = _to_minutes(working_hours.end)

    if ws >= we:
        return []

    dur = int(duration.total_seconds() // 60)
    buf = int(buffer.total_seconds() // 60)

    if dur <= 0 or dur > (we - ws) or n <= 0:
        return []

    # ---- Normalize busy intervals ----
    busy = []
    for b in busy_intervals:
        s = _to_minutes(b.start)
        e = _to_minutes(b.end)

        if s >= e:
            return []

        # clip to working hours
        s = max(s, ws)
        e = min(e, we)
        if s < e:
            busy.append((s, e))

    # merge overlaps
    busy = _merge(busy)

    # apply buffer
    busy = [(s - buf, e + buf) for s, e in busy]

    # re-merge after expansion
    busy = _merge(busy)

    # clip again to working hours
    clipped = []
    for s, e in busy:
        s = max(s, ws)
        e = min(e, we)
        if s < e:
            clipped.append((s, e))
    busy = clipped

    # ---- Apply candidate window ----
    search_start, search_end = ws, we
    if candidate_window:
        cs = _to_minutes(candidate_window.start)
        ce = _to_minutes(candidate_window.end)
        if cs >= ce:
            return []
        search_start = max(search_start, cs)
        search_end = min(search_end, ce)
        if search_start >= search_end:
            return []

    # ---- Compute free intervals ----
    free = []
    prev = ws
    for s, e in busy:
        if prev < s:
            free.append((prev, s))
        prev = max(prev, e)
    if prev < we:
        free.append((prev, we))

    # clip free to search window
    free_clipped = []
    for s, e in free:
        s = max(s, search_start)
        e = min(e, search_end)
        if s < e:
            free_clipped.append((s, e))

    # ---- Generate slots ----
    result = []
    for s, e in free_clipped:
        last_start = e - dur
        t = s
        while t <= last_start:
            result.append(Slot(start_time=_to_time(t)))
            if len(result) >= n:
                return result
            t += 1

    return result