import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unseen_sessions import compile_case, evaluate_case


class UnseenSessionsTests(unittest.TestCase):
    def test_oracle_detects_wrong_fare_and_accepts_contract_result(self):
        case={'title':'Harness fixture','intent':'Check a synthetic receipt','minutes':2,'login':[['a','b']],
              'orgs':[['Example','1','.25','1','1']],
              'rides':[{'select':'Example','miles':'bad|2.5','survey':'n','ratings':[]}],
              'shutdown':'Example','checks':['receipts','retries']}
        args,stdin,_,_,_=compile_case(case)
        self.assertEqual(args,['--test-minutes','2'])
        self.assertIn('bad\n2.5\n',stdin)
        stdout='Error: Enter a number\nCurrent Ride Information\nExample\n1\t2.5\t2\t4.00\n'
        def passed(text):
            return all(x['passed'] for x in evaluate_case(case,{'stdout':text,'return_code':0,'output_truncated':False},{}))
        self.assertTrue(passed(stdout))
        self.assertFalse(passed(stdout.replace('4.00','3.50')))
        self.assertFalse(passed(stdout.replace('Error: Enter a number','')))

    def test_rejects_valid_value_before_a_stated_retry(self):
        case={'title':'Harness fixture','intent':'Invalid input design','minutes':None,'login':[['a','b']],
              'orgs':[['Example','1|2','1','1','1']],'rides':[],'shutdown':'Example','checks':['file_totals']}
        with self.assertRaises(ValueError):
            compile_case(case)
