import unittest
from reasoning_data import records
from verified_reasoner import OPS,predicate,decide
class ReasoningTests(unittest.TestCase):
    def test_teacher(self):
        data=records();self.assertEqual(sum(map(len,data.values())),1150)
        for rows in data.values():
            for r in rows:self.assertEqual(predicate(r['op'],r['args'][:OPS[r['op']]])[0],r['expected'])
        train={r['id'] for r in data['train']};self.assertFalse(train & {r['id'] for s in ('dev','test') for r in data[s]})
    def test_fail_closed(self):
        for prediction in (None,False):
            self.assertEqual(decide(prediction,True),('rejected',None));self.assertEqual(decide(prediction,True,True),('symbolic_fallback',True))
        self.assertEqual(decide(False,False),('verified_neural',False))
        with self.assertRaises(ValueError):predicate('and',[2,0])
        with self.assertRaises(ValueError):predicate('eval',[0])
if __name__=='__main__':unittest.main()
