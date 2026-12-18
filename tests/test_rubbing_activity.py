"""Display counts use source motion, not mark detections or frame totals."""
import unittest
import numpy as np
from engines.purity.rubbing_activity import RubbingActivity
from engines.purity.multi_region import MultiRegionSession

def mask(x,y=80):
    image=np.zeros((256,256),bool);image[y:y+10,x:x+10]=True
    return image

class RubbingActivityTests(unittest.TestCase):
    def test_back_and_forth_counts_two_strokes_with_one_episode(self):
        counter=RubbingActivity()
        for t,x in ((1,50),(1.2,54),(1.4,62),(1.6,58),(1.8,50)):
            counter.contact(mask(x),t)
        result=counter.snapshot([])
        self.assertEqual(1,result['episode_count']);self.assertEqual(2,result['estimated_stroke_count'])

    def test_more_than_two_strokes_and_episodes_have_no_two_count_limit(self):
        counter=RubbingActivity()
        for episode in range(4):
            for i,x in enumerate((50,62,50,62,50)):
                counter.contact(mask(x),episode*3+i*.2+1)
            counter.departure(episode*3+2)
        result=counter.snapshot([])
        self.assertEqual(4,result['episode_count']);self.assertEqual(16,result['estimated_stroke_count'])

    def test_repeated_frames_and_stationary_jitter_do_not_add_strokes(self):
        counter=RubbingActivity()
        for i in range(20):
            counter.contact(mask(50+i%3),i*.1+1)
            counter.contact(mask(80),i*.1+1) # same source timestamp
        self.assertEqual(0,counter.snapshot([])['estimated_stroke_count'])

    def test_missing_observations_do_not_invent_a_lift_or_a_second_episode(self):
        counter=RubbingActivity();counter.contact(mask(50),1);counter.contact(mask(62),1.2)
        counter.contact(mask(50),4);counter.contact(mask(62),4.2)
        result=counter.snapshot([])
        self.assertEqual(1,result['episode_count']);self.assertEqual(1,result['estimated_stroke_count'])
        self.assertIn('CONTACT_OBSERVATION_GAP',result['episodes'][0]['uncertainties'])

    def test_another_jewels_tail_contact_does_not_increment_old_rubbing_counts(self):
        session=MultiRegionSession('Multi-Region Logic')
        session.note_contact(mask(50),1)
        session.note_contact(mask(62),2,count_activity=False)
        self.assertEqual(0,session.snapshot()['rubbing_activity']['estimated_stroke_count'])

    def test_model_observations_are_separate_from_episodes_and_strokes(self):
        session=MultiRegionSession('Multi-Region Logic')
        for i in range(10):session.add_marks(mask(50),i)
        result=session.snapshot()
        self.assertEqual(1,result['rubbed_region_count'])
        self.assertEqual(0,result['rubbing_activity']['episode_count'])

    def test_activity_boundary_preserves_unknown_lift_and_counts(self):
        counter=RubbingActivity();counter.contact(mask(50),1);counter.contact(mask(62),1.2)
        counter.close(2)
        result=counter.snapshot([])
        self.assertEqual('PARTIAL_OBSERVATION',result['status'])
        self.assertEqual(1,result['estimated_stroke_count'])
        self.assertEqual('ACTIVITY_BOUNDARY',result['episodes'][0]['end_reason'])

if __name__=='__main__':unittest.main()
