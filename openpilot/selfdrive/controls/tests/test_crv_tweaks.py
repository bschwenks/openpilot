from types import SimpleNamespace as NS

from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.crv_tweaks import HillHold, StopGap


def make_sm(v_ego=18., grade=0.08, a_model=-0.5, v_plan=None, lead=None, plan_end=0., force_decel=False, gas=False):
  v_plan = v_ego if v_plan is None else v_plan
  lead = NS(**({'present': False, 'dRel': 0., 'vLead': 0., 'vRel': 0., 'modelProb': 0.} | (lead or {})))
  return {
    'carState': NS(vEgo=v_ego, gasPressed=gas),
    'controlsState': NS(forceDecel=force_decel),
    'carControl': NS(orientationNED=[0., grade, 0.]),
    'radarState': NS(leadOne=lead, leadTwo=NS(present=False)),
    'modelV2': NS(velocity=NS(x=[v_ego, v_plan], t=[0., 10.]), position=NS(x=[0., plan_end]),
                  action=NS(desiredAcceleration=a_model, shouldStop=False)),
  }


STOPPED = {'present': True, 'dRel': 7., 'vLead': 0., 'vRel': -1., 'modelProb': 1.}


class TestHillHold(OpenpilotTestCase):
  def run_hill(self, a=-0.5, curve_offset=0., **kwargs):
    hill = HillHold(DT_MDL)
    for _ in range(40):
      out = hill.update(make_sm(a_model=a, **kwargs), a, a, curve_offset)
    return out

  def test_climb_with_clear_road(self):
    self.assertAlmostEqual(self.run_hill(), HillHold.MAX_DECEL)

  def test_other_slowdowns_unchanged(self):
    for kwargs in ({'grade': 0.02}, {'grade': -0.08}, {'v_plan': 10.}, {'v_ego': 8.}, {'a': -1.5}, {'curve_offset': -0.2},
                   {'lead': STOPPED | {'dRel': 30., 'vRel': 0.}}, {'lead': STOPPED | {'dRel': 80., 'vRel': -10.}}):
      self.assertEqual(self.run_hill(**kwargs), kwargs.get('a', -0.5), kwargs)

  def test_acceleration_unchanged(self):
    self.assertEqual(self.run_hill(a=0.4), 0.4)


class TestStopGap(OpenpilotTestCase):
  def run_gap(self, n=40, **kwargs):
    gap = StopGap(DT_MDL)
    for _ in range(n):
      gap.update(make_sm(**({'v_ego': 1., 'lead': STOPPED, 'plan_end': 1.} | kwargs)))
    return gap

  def test_rolls_closer(self):
    gap = self.run_gap()
    self.assertTrue(gap.active)
    self.assertGreater(gap.limit(-0.5), -0.5)
    self.assertLess(gap.limit(-0.5), 0.)

  def test_normal_stop_otherwise(self):
    for kwargs in ({'lead': None}, {'v_ego': 6.}, {'v_ego': 0.2}, {'gas': True}, {'force_decel': True}, {'n': 5},
                   {'lead': STOPPED | {'dRel': StopGap.TARGET}}, {'lead': STOPPED | {'vLead': 2.}}, {'lead': STOPPED | {'modelProb': 0.6}},
                   {'lead': STOPPED | {'dRel': 12.}}):
      gap = self.run_gap(**kwargs)
      self.assertFalse(gap.active, kwargs)
      self.assertEqual(gap.limit(-0.5), -0.5)

  def test_never_changes_hard_braking_or_gas(self):
    gap = self.run_gap()
    for a in (-3.5, -2., -1.6, 0., 1.):
      self.assertEqual(gap.limit(a), a)
