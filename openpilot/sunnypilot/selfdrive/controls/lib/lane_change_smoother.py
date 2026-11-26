"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Lane change speed: limits how quickly steering moves into the adjacent lane.
Adapted from StarPilot's lane-change smoothing (MIT, https://github.com/StarPilotHQ/StarPilot).
"""
import math

from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import MAX_LATERAL_JERK, MIN_SPEED

LaneChangeState = log.LaneChangeState

LANE_CHANGE_SPEED_MIN_LEVEL = 1
LANE_CHANGE_SPEED_MAX_LEVEL = 10
LANE_CHANGE_SPEED_DEFAULT_LEVEL = 5

DURATION_SLOWEST_S = 8.0  # level 1
DURATION_FASTEST_S = 3.0  # level 10: no added limit, stock behavior
RELEASE_TIME_S = 2.0      # ease back to stock limits after a lane change
FACTOR_RISE_TAU_S = 0.2   # smoothing when the limit loosens
REVERSAL_DEADBAND = 5e-5  # 1/m, ignore tiny opposite-direction steps
ENTRY_DIRECTION_MIN = 2e-4  # 1/m, step size that sets the lane-change direction

MANEUVER_STATES = (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing)


def level_to_duration(level) -> float:
  """Map the 1-10 setting to a target lane-change duration in seconds (higher level = quicker)."""
  try:
    level = float(level)
  except (TypeError, ValueError):
    level = LANE_CHANGE_SPEED_DEFAULT_LEVEL
  if not math.isfinite(level):
    level = LANE_CHANGE_SPEED_DEFAULT_LEVEL
  level = min(max(level, LANE_CHANGE_SPEED_MIN_LEVEL), LANE_CHANGE_SPEED_MAX_LEVEL)
  span = LANE_CHANGE_SPEED_MAX_LEVEL - LANE_CHANGE_SPEED_MIN_LEVEL
  return DURATION_SLOWEST_S - (level - LANE_CHANGE_SPEED_MIN_LEVEL) * (DURATION_SLOWEST_S - DURATION_FASTEST_S) / span


def base_factor(duration: float) -> float:
  """Fraction of the stock curvature rate limit allowed while a lane change is in progress."""
  if not DURATION_FASTEST_S < duration <= DURATION_SLOWEST_S:
    return 1.0
  return min(1.0, math.pi ** 3 * 3.5 / duration ** 3 * 1.3 / MAX_LATERAL_JERK)


class LaneChangeSmoother:
  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.release = 0.0
    self.entry_sign = 0.0
    self.previous_factor = 1.0
    self.locked_duration: float | None = None
    self.prev_maneuver = False

  def update(self, *, active: bool, lane_change_state, speed: float, duration: float,
             previous: float, desired: float) -> float:
    """Return a 0-1 scale for the curvature rate limit on this control step.

    The duration is locked in when a lane change starts, so changing the setting
    mid-maneuver does not alter that maneuver's pace.
    """
    if not active or not all(math.isfinite(v) for v in (speed, duration, previous, desired)):
      self.reset()
      return 1.0

    maneuver = lane_change_state in MANEUVER_STATES
    if maneuver and not self.prev_maneuver:
      self.locked_duration = duration
    self.prev_maneuver = maneuver
    if (maneuver or self.release > 0.0) and self.locked_duration is not None:
      duration = self.locked_duration

    base = base_factor(duration)
    if base >= 1.0:
      self.release = 0.0
      self.entry_sign = 0.0
      self.previous_factor = 1.0
      return 1.0

    if maneuver:
      self.release = RELEASE_TIME_S
      if self.entry_sign == 0.0 and abs(desired - previous) > ENTRY_DIRECTION_MIN:
        self.entry_sign = math.copysign(1.0, desired - previous)
    else:
      self.release = max(0.0, self.release - DT_CTRL)
      if self.release <= 0.0:
        self.entry_sign = 0.0

    factor = 1.0
    if self.release > 0.0:
      progress = 1.0 - self.release / RELEASE_TIME_S
      factor = base + (1.0 - base) * progress
      step = desired - previous
      # If the plan swings back against the lane-change direction (e.g. aborting), allow a quicker response
      if self.entry_sign and abs(step) > REVERSAL_DEADBAND and math.copysign(1.0, step) == -self.entry_sign:
        pursuit = (max(abs(step) - REVERSAL_DEADBAND, 0.0) / 0.2) * max(speed, 1.0) ** 2 / MAX_LATERAL_JERK
        factor = max(factor, min(0.6 + 0.4 * progress, factor + pursuit))
      # Loosen gradually rather than jumping back to the stock limit
      if factor > self.previous_factor:
        factor = self.previous_factor + (1.0 - math.exp(-DT_CTRL / FACTOR_RISE_TAU_S)) * (factor - self.previous_factor)

    self.previous_factor = factor
    return max(0.0, min(1.0, factor))


def limit_rate(speed: float, previous: float, desired: float, factor: float) -> float:
  """Limit the change in desired curvature to factor * the stock rate limit. Never slows a return toward straight."""
  if factor >= 1.0 or previous * (desired - previous) < 0.0:
    return desired
  step = MAX_LATERAL_JERK / max(speed, MIN_SPEED) ** 2 * DT_CTRL * factor
  return max(previous - step, min(previous + step, desired))
