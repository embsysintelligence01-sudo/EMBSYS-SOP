import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

from engines.purity.selective_recovery import ObservationCache, RecoveryBudget, sample_indices
from engines.purity.workflow import ContinuousMonitor


class SelectiveRecoveryTests(unittest.TestCase):
    def test_negative_live_observation_and_replay_result_are_reused(self):
        runtime=SimpleNamespace(acid_observations=ObservationCache(),recovery_mode='Fast Selective Recovery',
                                _detect=Mock(return_value=(2.,'cycle',[dict(confidence=.4)])),
                                _acid_cancelled=lambda cycle:False)
        replay=MethodType(ContinuousMonitor._replay_acid,runtime)
        attempt={'id':'cycle'}
        stone=(0,0,100,100)
        runtime.acid_observations.put(('cycle',1.,stone),([], 'live'))
        budget=RecoveryBudget(runtime.recovery_mode,max_calls=1)
        self.assertEqual([],replay(attempt,None,1.,stone,budget))
        self.assertEqual([dict(confidence=.4)],replay(attempt,None,2.,stone,budget))
        self.assertEqual([dict(confidence=.4)],replay(attempt,None,2.,stone,budget))
        self.assertIsNone(replay(attempt,None,3.,stone,budget))
        runtime._detect.assert_called_once()
        self.assertEqual({'acid':2},budget.summary()['reused'])

    def test_other_crop_and_missing_observations_do_not_reuse_live_result(self):
        runtime=SimpleNamespace(acid_observations=ObservationCache(),recovery_mode='Live Observations Only',
                                _detect=Mock())
        replay=MethodType(ContinuousMonitor._replay_acid,runtime)
        runtime.acid_observations.put(('cycle',1.,(0,0,100,100)),([], 'live'))
        self.assertIsNone(replay({'id':'cycle'},None,1.,(1,1,101,101),RecoveryBudget(runtime.recovery_mode)))
        runtime._detect.assert_not_called()

    def test_sampling_keeps_nearby_real_frames_and_spans_window(self):
        entries=[{'timestamp':i/10} for i in range(101)]
        selected=sample_indices(entries,6,(5.1,))
        self.assertEqual(6,len(set(selected)))
        self.assertIn(51,selected)
        self.assertEqual((0,100),(selected[0],selected[-1]))
