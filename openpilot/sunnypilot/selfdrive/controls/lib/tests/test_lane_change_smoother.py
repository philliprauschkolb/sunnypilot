"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math

import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import MAX_LATERAL_JERK
from openpilot.sunnypilot.selfdrive.controls.lib.lane_change_smoother import (
  LaneChangeSmoother, RELEASE_TIME_S, base_factor, level_to_duration, limit_rate,
)

LCS = log.LaneChangeState
SPEED = 30.0  # m/s


def run(smoother, state, duration, previous=0.0, desired=0.001, speed=SPEED, active=True):
  return smoother.update(active=active, lane_change_state=state, speed=speed, duration=duration,
                         previous=previous, desired=desired)


class TestLevelMapping:
  def test_endpoints_and_default(self):
    assert level_to_duration(1) == pytest.approx(8.0)
    assert level_to_duration(10) == pytest.approx(3.0)
    assert level_to_duration(5) == pytest.approx(8.0 - 4 * 5 / 9)

  @pytest.mark.parametrize("bad", [None, "x", float("nan"), float("inf")])
  def test_invalid_falls_back_to_default(self, bad):
    assert level_to_duration(bad) == pytest.approx(level_to_duration(5))

  def test_out_of_range_is_clamped(self):
    assert level_to_duration(0) == pytest.approx(level_to_duration(1))
    assert level_to_duration(42) == pytest.approx(level_to_duration(10))

  def test_higher_level_is_quicker(self):
    factors = [base_factor(level_to_duration(level)) for level in range(1, 11)]
    assert all(a < b for a, b in zip(factors, factors[1:], strict=False))
    assert factors[-1] == 1.0  # level 10 = stock
    assert 0.0 < factors[0] < 0.1


class TestSmoother:
  def test_no_limit_outside_lane_change(self):
    s = LaneChangeSmoother()
    for state in (LCS.off, LCS.preLaneChange):
      assert run(s, state, level_to_duration(1)) == 1.0

  def test_limits_during_lane_change(self):
    s = LaneChangeSmoother()
    duration = level_to_duration(5)
    for state in (LCS.laneChangeStarting, LCS.laneChangeFinishing):
      assert run(s, state, duration) == pytest.approx(base_factor(duration))

  def test_level_10_is_stock(self):
    s = LaneChangeSmoother()
    assert run(s, LCS.laneChangeStarting, level_to_duration(10)) == 1.0

  def test_inactive_resets(self):
    s = LaneChangeSmoother()
    run(s, LCS.laneChangeStarting, level_to_duration(1))
    assert run(s, LCS.laneChangeStarting, level_to_duration(1), active=False) == 1.0
    assert s.release == 0.0

  def test_non_finite_inputs_pass_through(self):
    s = LaneChangeSmoother()
    assert run(s, LCS.laneChangeStarting, level_to_duration(1), desired=float("nan")) == 1.0

  def test_releases_gradually_to_stock(self):
    s = LaneChangeSmoother()
    duration = level_to_duration(1)
    base = run(s, LCS.laneChangeStarting, duration)
    factors = [run(s, LCS.off, duration) for _ in range(int((RELEASE_TIME_S + 1.0) / DT_CTRL))]
    assert all(b >= a for a, b in zip(factors, factors[1:], strict=False))
    assert factors[0] < 0.2 and factors[0] >= base
    assert factors[-1] == 1.0

  def test_setting_change_does_not_alter_maneuver_in_progress(self):
    s = LaneChangeSmoother()
    slow = level_to_duration(1)
    first = run(s, LCS.laneChangeStarting, slow)
    assert run(s, LCS.laneChangeStarting, level_to_duration(10)) == pytest.approx(first)
    # a new lane change after release adopts the new setting
    for _ in range(int((RELEASE_TIME_S + 1.0) / DT_CTRL)):
      run(s, LCS.off, level_to_duration(10))
    assert run(s, LCS.laneChangeStarting, level_to_duration(10)) == 1.0

  def test_reversal_loosens_limit(self):
    s = LaneChangeSmoother()
    duration = level_to_duration(1)
    run(s, LCS.laneChangeStarting, duration, previous=0.0, desired=0.001)  # entering to the left (+)
    steady = run(s, LCS.laneChangeStarting, duration, previous=0.001, desired=0.002)
    reversed_ = run(s, LCS.laneChangeStarting, duration, previous=0.002, desired=0.0)
    assert reversed_ > steady


class TestLimitRate:
  def test_passthrough_when_factor_is_one(self):
    assert limit_rate(SPEED, 0.0, 0.01, 1.0) == 0.01

  def test_scaled_step(self):
    step = MAX_LATERAL_JERK / SPEED ** 2 * DT_CTRL * 0.5
    assert limit_rate(SPEED, 0.0, 0.01, 0.5) == pytest.approx(step)
    assert limit_rate(SPEED, 0.0, -0.01, 0.5) == pytest.approx(-step)

  def test_never_slows_return_toward_straight(self):
    assert limit_rate(SPEED, 0.01, 0.0, 0.05) == 0.0
    assert limit_rate(SPEED, -0.01, 0.0, 0.05) == 0.0

  def test_small_change_not_limited(self):
    assert math.isclose(limit_rate(SPEED, 0.0, 1e-7, 0.05), 1e-7)
