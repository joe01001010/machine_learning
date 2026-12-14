import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calculator_feature_loop import FeatureRun, distinct_cases


class FeatureReviewTests(unittest.TestCase):
    def test_test_validity_is_independent_of_new_behavior_seed_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = FeatureRun.__new__(FeatureRun)
            run.exp = Mock(root=root, app=root)
            run.exp.save.side_effect = lambda path, value: self.save(root/path, value)
            run.resume_design = None
            run.feature = {'requirements': ['Add a new command and preserve the old command.']}
            run.events = []
            template = dict(purpose='exercise command', requirements=[1], stdin='', expected_exit_code=0)
            examples = [dict(template,kind='new_behavior',args=['new'],expected_stdout='new answer'),
                        dict(template,kind='preservation',args=['old'],expected_stdout='guess')]
            run.measure = Mock(return_value=[
                dict(stdout='seed-only failure',return_code=1,host_match=False,execution_status='COMPLETED',output_truncated=False),
                dict(stdout='recorded answer',return_code=0,host_match=False,execution_status='COMPLETED',output_truncated=False)])

            def reply(role, instruction, context, schema, limit):
                if role == 'tester':
                    return {'cases':examples}
                self.assertEqual(role,'reviewer')
                self.assertNotIn('seed-only failure',json.dumps(context))
                self.assertEqual([c['expected_stdout'] for c in context['cases']],['new answer','recorded answer'])
                return {'defects':[]}

            run.ask = reply
            run.design()
            self.assertTrue((root/'freeze.json').exists())
            self.assertEqual(len(run.plan),2)

    @staticmethod
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value),encoding='utf-8')

    def test_duplicate_inputs_cannot_hide_conflicting_feature_answers(self):
        case = dict(kind='new_behavior',args=['new'],stdin='',requirements=[1],expected_exit_code=0,expected_stdout='x')
        self.assertEqual(distinct_cases([case,dict(case,requirements=[2])])[0]['requirements'],[1,2])
        with self.assertRaisesRegex(ValueError,'Conflicting expectations'):
            distinct_cases([case,dict(case,expected_stdout='y')])
