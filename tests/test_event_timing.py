import unittest
from mp_pipeline.event_timing import event_timing


def row(s,e,label='off_task'):return dict(start_sec=s,end_sec=e,label_id=label)


class EventTimingTests(unittest.TestCase):
    def test_shifted_event(self):
        r=[row(12,22)];gt=[(10,20,0)]
        self.assertEqual(event_timing(r,gt,0)['per_class']['off_task']['matches'],0)
        self.assertEqual(event_timing(r,gt,2)['per_class']['off_task']['matches'],1)

    def test_wrong_category_and_long_prediction(self):
        gt=[(10,20,0)]
        self.assertEqual(event_timing([row(10,20,'on_task')],gt,2)['per_class']['off_task']['matches'],0)
        self.assertEqual(event_timing([row(0,100)],gt,2)['per_class']['off_task']['matches'],0)

    def test_one_prediction_cannot_match_two_events(self):
        result=event_timing([row(11,13)],[(10,12,0),(12,14,0)],2)
        self.assertEqual(result['per_class']['off_task']['matches'],1)

    def test_matching_maximizes_number_of_matches(self):
        # First human event can match either prediction; second can only match first.
        result=event_timing([row(11,12),row(9,10)],[(10,11,0),(12,13,0)],1)
        self.assertEqual(result['per_class']['off_task']['matches'],2)

    def test_bad_tolerance(self):
        for t in [-1,float('nan')]:
            with self.assertRaises(ValueError):event_timing([],[],t)
