"""
CR-V tweaks for the longitudinal planner. Both only ever soften a slowdown that the planner already asked for:
they never add gas, and never return less than what the planner asked for.
"""
import numpy as np
from openpilot.common.filter_simple import FirstOrderFilter

MPH = 0.44704


class HillHold:
  """The driving model eases off on steep climbs, even with a clear road. Limit that to a gentle slowdown."""
  ENABLED = True
  MIN_GRADE = 0.05         # rise over run
  MAX_DECEL = -0.1         # m/s^2, strongest slowdown while the tweak is fully active
  MIN_SPEED = 25. * MPH
  MAX_MODEL_DECEL = -1.0   # m/s^2, a stronger request than this is not about the hill
  MAX_PLAN_DROP = 4. * MPH  # the model's plan at 4 s and at its end must stay this close to the current speed
  MIN_LEAD_DIST = 40.      # m
  MAX_LEAD_CLOSING = 3.    # m/s
  RAMP_T = 0.5             # s

  def __init__(self, dt):
    self.dt = dt
    self.grade = FirstOrderFilter(0.0, 0.5, dt, initialized=False)
    self.weight = 0.0

  def reset(self):
    self.grade.initialized = False
    self.weight = 0.0

  def road_clear(self, sm, a_model):
    v_ego = sm['carState'].vEgo
    model = sm['modelV2']
    if len(model.velocity.x) == 0 or model.action.shouldStop or a_model < self.MAX_MODEL_DECEL or v_ego < self.MIN_SPEED:
      return False
    v_plan = min(np.interp(4.0, model.velocity.t, model.velocity.x), model.velocity.x[-1])
    if v_plan < v_ego - self.MAX_PLAN_DROP:
      return False
    for lead in (sm['radarState'].leadOne, sm['radarState'].leadTwo):
      if lead.present and (lead.dRel < self.MIN_LEAD_DIST or lead.vRel < -self.MAX_LEAD_CLOSING):
        return False
    return True

  def update(self, sm, a_e2e, a_model, curve_offset):
    orientation = sm['carControl'].orientationNED
    if not self.ENABLED or len(orientation) != 3:
      self.reset()
      return a_e2e
    self.grade.update(float(np.tan(orientation[1])))

    if curve_offset != 0.0 or not self.road_clear(sm, a_model):
      self.weight = 0.0  # a reason to slow down: give the slowdown back at once
    else:
      step = self.dt / self.RAMP_T
      self.weight = float(np.clip(self.weight + (step if self.grade.x > self.MIN_GRADE else -step), 0.0, 1.0))

    return a_e2e + self.weight * max(self.MAX_DECEL - a_e2e, 0.0)


class StopGap:
  """Roll closer to a stopped car at the end of a stop, instead of stopping about 20 ft back."""
  ENABLED = True
  TARGET = 4.2             # m, distance to stop at as measured by the camera
  MAX_SPEED = 10. * MPH    # braking from higher speeds is unchanged
  MAX_LEAD_SPEED = 0.5     # m/s, the car ahead counts as stopped below this
  MOVING_LEAD_SPEED = 1.0  # m/s, and as moving again above this
  MIN_LEAD_PROB = 0.9
  MIN_ROOM = 0.3           # m, this close to the target the normal stop takes over
  MAX_MODEL_GAP = 8.0      # m, a model that wants to stop further back than this is stopping for something else
  SOFTEN_BP = [-1.6, -0.8]  # m/s^2, the harder the braking request...
  SOFTEN_V = [0.0, 0.8]     # m/s^2, ...the less it is softened
  CONFIRM_T = 0.5          # s the stopped car must be confirmed
  RAMP_T = 0.5             # s
  HOLD_SPEED = 0.3         # m/s, below this the car just stops

  def __init__(self, dt):
    self.dt = dt
    self.reset()

  def reset(self):
    self.confirmed_t = 0.0
    self.weight = 0.0
    self.a_floor = 0.0

  @property
  def active(self):
    return self.weight > 0.0

  def lead_stopped(self, sm):
    lead, lead_two = sm['radarState'].leadOne, sm['radarState'].leadTwo
    max_speed = self.MOVING_LEAD_SPEED if self.confirmed_t > 0.0 else self.MAX_LEAD_SPEED
    if not lead.present or lead.modelProb < self.MIN_LEAD_PROB or abs(lead.vLead) > max_speed:
      return False
    return not (lead_two.present and lead_two.dRel < lead.dRel - 0.5)

  def update(self, sm):
    """Call once per cycle, before limit()"""
    v_ego = sm['carState'].vEgo
    if not self.ENABLED or v_ego > self.MAX_SPEED or sm['carState'].gasPressed or sm['controlsState'].forceDecel or \
       not self.lead_stopped(sm):
      self.reset()
      return
    self.confirmed_t += self.dt

    lead = sm['radarState'].leadOne
    pos = sm['modelV2'].position.x
    model_gap = lead.dRel - pos[-1] if len(pos) else np.inf  # where the model would stop, behind the lead
    room = lead.dRel - self.TARGET
    if room < self.MIN_ROOM or v_ego < self.HOLD_SPEED or model_gap > self.MAX_MODEL_GAP:
      self.reset()
      return

    if self.confirmed_t >= self.CONFIRM_T:
      self.weight = min(self.weight + self.dt / self.RAMP_T, 1.0)
    self.a_floor = -v_ego**2 / (2 * room)  # steady braking that ends at the target

  def limit(self, a_target):
    max_soften = np.interp(a_target, self.SOFTEN_BP, self.SOFTEN_V)
    return a_target + self.weight * min(max(self.a_floor - a_target, 0.0), max_soften)
