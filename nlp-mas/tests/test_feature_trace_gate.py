import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calculator_feature_loop import (FeatureRun, application_sources, complementary_checkpoint, needs_strategy_review,
                                     preservation_reference, proposal_feedback, submitted_source)
from experiment import Experiment


class FeatureTraceGateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        exp = Experiment.__new__(Experiment)
        exp.root = Path(temp.name)
        exp.app = exp.root / 'app'
        exp.extensions = {'.py'}
        self.snapshot = exp.root / 'rounds/000/source'
        self.original = 'def render():\n    return "old"\n'
        for directory in (exp.app, self.snapshot):
            directory.mkdir(parents=True)
            (directory / 'app.py').write_text(self.original, encoding='utf-8')
        run = FeatureRun.__new__(FeatureRun)
        run.exp = exp
        run.prompt = 'Change the observable result.'
        run.feature = {'requirements': ['Return the new output.']}
        run.plan = [{'test_case_id': 'F01', 'args': ['a'], 'stdin': 'from plan'}]
        self.failures = [
            {'test': name, 'args': [arg], 'expected': ['new', 0], 'observed': ['old', 0]}
            for name, arg in [('F01', 'a'), ('C01', 'b')]
        ]
        run.history = [{'round': 0, 'failures': self.failures, 'hashes': exp.hashes(exp.app)}]
        run.diagnosis_cache = {}
        run.case_reviews = {}
        run.discarded = None
        run.review_plan = False
        run.reference = {}
        run.archived_grades = []
        run.policies = {}
        self.run_record = run
        self.event = {'sequence': 7, 'file': 'app.py', 'function': 'render', 'line': 2,
                      'source': 'return "old"', 'event': 'return', 'detail': 'old'}
        self.trace = {'stdout': 'old', 'return_code': 0, 'visited': [], 'locations': [self.event]}
        patcher = patch('calculator_feature_loop.collect_trace', return_value=self.trace)
        self.collect = patcher.start()
        self.addCleanup(patcher.stop)
        run.ask = Mock(side_effect=self.approving_reply)

    def approving_reply(self, role, instruction, context, schema, limit):
        if role == 'diagnostician':
            self.assertEqual(schema['properties']['causal_event']['enum'], ['7'])
            return {'causal_event': '7', 'cause': 'Returns old output.', 'expected_effect_of_repair': 'Returns new output.'}
        self.assertEqual(role, 'trace_reviewer')
        self.assertEqual(context['cited_event'], self.event)
        return {'statement_explains_mismatch':True, 'claims_match_trace':True, 'decisive_event':'7', 'reason': 'Observed the claimed result.'}

    def test_each_failure_has_approved_source_evidence_bound_to_the_grade(self):
        run = self.run_record
        diagnoses = run.diagnose(1)
        self.assertEqual([d['test'] for d in diagnoses], ['F01', 'C01'])
        for d in diagnoses:
            for key in ('file', 'function', 'line', 'source'):
                self.assertEqual(d[key], self.event[key])
        self.assertEqual([call.args[2]['stdin'] for call in self.collect.call_args_list], ['from plan', ''])
        self.assertEqual([call.args[0] for call in run.ask.call_args_list], ['diagnostician', 'trace_reviewer'] * 2)
        gate = json.loads((run.exp.root / 'rounds/001/trace_gate.json').read_text())
        self.assertEqual(gate['hashes'], run.exp.hashes(self.snapshot))
        self.assertEqual(gate['diagnoses'], diagnoses)
        self.assertEqual(run.diagnose(2), diagnoses)
        self.assertEqual(self.collect.call_count, 2)
        self.failures[0]['observed'] = ['new failure', 1]
        with self.assertRaisesRegex(ValueError, 'F01'):
            run.diagnose(3)
        self.assertEqual(self.collect.call_count, 3)

    def test_archive_tampering_stops_diagnosis_before_collecting_evidence(self):
        (self.snapshot / 'app.py').write_text('changed after grading', encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'snapshot'):
            self.run_record.diagnose(1)
        self.collect.assert_not_called()

    def test_rollback_feedback_carries_actual_outputs_without_test_files(self):
        (self.snapshot / 'test.py').write_text('private_test = True\n')
        current = application_sources(self.snapshot)
        self.assertEqual(current, {'app.py':self.original})
        rejected = {'app.py':'def render():\n    return "failed"\n'}
        for failure in self.failures:
            failure['observed'] = ['failed\n', 0]
        record = proposal_feedback(current, rejected, self.failures, {'F01'})
        self.assertIn('+    return "failed"', record['diff'])
        self.assertNotIn('private_test', record['diff'])
        self.assertEqual(record['failed_checks'][0]['observed'], ['failed',0])
        self.assertEqual(record['failed_checks'][1]['observed'], ['failed\n',0])
        self.assertEqual(self.failures[0]['observed'], ['failed\n',0])

    def test_local_strategy_review_detects_plateau_and_regression(self):
        base = dict(feature_passed=2, regressions_passed=3, failures=['a'])
        self.assertFalse(needs_strategy_review([base]))
        self.assertTrue(needs_strategy_review([base, dict(base,failures=['b'])]))
        self.assertTrue(needs_strategy_review([base, dict(base,feature_passed=3,regressions_passed=2)]))
        self.assertFalse(needs_strategy_review([base, dict(base,feature_passed=3)]))
        self.assertFalse(needs_strategy_review([base, dict(base,failures=[])]))

    def test_comparison_retrieves_a_different_success_on_the_same_suite(self):
        base = dict(feature_passed=2, regressions_passed=3, failures=[{'test':'a'}], hashes={'app.py':'1'})
        other = dict(base,failures=[{'test':'b'}],hashes={'app.py':'2'})
        same = dict(base,hashes={'app.py':'3'})
        worse = dict(other,regressions_passed=1, hashes={'app.py':'4'})
        self.assertIsNone(complementary_checkpoint(base,[('same',same)]))
        self.assertEqual(complementary_checkpoint(base,[('worse',worse),('prior',other),('same',same)]),
                         ('prior',other,['a'],['b']))

    def test_contract_review_is_blind_to_implementation_and_reuses_the_same_disagreement(self):
        run = self.run_record
        run.plan[0].update(kind='preservation',expected_stdout='new',expected_exit_code=0)
        run.calls=0
        run.ask.side_effect = None
        run.ask.return_value = 'A scoped rule.'
        comparison = dict(passes_only_in_current=['F01'],passes_only_in_other=['F02'],diff_from_current='unseen')
        self.assertEqual(run.contract_review(1,comparison),'A scoped rule.')
        self.assertEqual(run.ask.call_args.args[0],'contract_analyst')
        context=run.ask.call_args.args[2]
        self.assertEqual(set(context),{'requirements','frozen_cases','disagreements'})
        self.assertEqual(context['frozen_cases'][0]['purpose'],'preservation')
        self.assertEqual(context['frozen_cases'][0]['proven_behavior'],'current')
        self.assertEqual(run.contract_review(2,comparison),'A scoped rule.')
        run.ask.assert_called_once()
        comparison.update(passes_only_in_current=['F02'],passes_only_in_other=['F01'])
        run.contract_review(3,comparison)
        self.assertEqual(run.ask.call_count,2)
        self.assertEqual(run.ask.call_args.args[2]['frozen_cases'][0]['proven_behavior'],'other')

    def test_complementary_versions_are_combined_only_by_model_submission(self):
        run = self.run_record
        run.calls = 0
        run.review_plan = True
        run.retained = run.history[0]
        run.plan[0].update(kind='new_behavior',expected_stdout='new',expected_exit_code=0)
        archive = run.exp.root/'other'
        other = archive/'rounds/003/source'
        other.mkdir(parents=True)
        (other/'app.py').write_text('def render():\n    return "alternate"\n')
        record=dict(round=3,hashes=run.exp.hashes(other),feature_passed=1,regressions_passed=1,
                    failures=[dict(self.failures[0],test='F02',args=['different'])])
        run.archived_grades=[(archive,record)]
        model_file = self.original.replace('old','model-combined')
        policy = {'use_current_when':'For alternate inputs.', 'use_other_when':'For standard inputs.'}
        selections = {'F01':'other','C01':'other','F02':'current'}
        def respond(role,instruction,context,schema,limit):
            if role in ('diagnostician','trace_reviewer'):
                return self.approving_reply(role,instruction,context,schema,limit)
            if role=='contract_analyst':
                return policy
            if role=='scope_reviewer':
                self.assertEqual(context['agent_policy'],policy)
                self.assertEqual(set(context),{'agent_policy','inputs'})
                return selections
            self.assertEqual(role,'coder')
            if schema:
                self.assertEqual(len(context['verified_failure_traces']),2)
                return {'files':[{'path':'app.py','change':'Resolve the conflict.'}]}
            self.assertIn('alternate',context['other']['app.py'])
            self.assertEqual(context['current']['app.py'],self.original)
            self.assertEqual(context['reviewed_selections'],selections)
            self.assertEqual(context['approved_rule_to_implement'],policy)
            self.assertEqual({e['test']:e['passing_version'] for e in context['grades']},selections)
            self.assertEqual((run.exp.app/'app.py').read_text(),self.original)
            return model_file
        run.ask.side_effect = respond
        run.implement(1,self.failures)
        self.assertEqual((run.exp.app/'app.py').read_text(),model_file)
        self.assertEqual(run.exp.hashes(other),record['hashes'])

    def test_swapped_or_unknown_scope_is_rejected_before_editing(self):
        run = self.run_record
        run.ask.side_effect = None
        merge={'agent_policy':'Choose one of the versions.', 'grades':[
            {'test':'A','input':['a'],'passing_version':'current'},
            {'test':'B','input':['b'],'passing_version':'other'}]}
        for choices in ({'A':'other','B':'current'},{'A':'unclear','B':'other'},{'A':'current'}):
            run.ask.return_value=choices
            result=run.review_merge(merge)
            self.assertFalse(result['approved'])
            self.assertTrue(result['conflicts'])
            self.assertNotIn('grades',run.ask.call_args.args[2])

    def test_ambiguous_file_replies_go_back_to_the_coder(self):
        fenced = '```python\n'+self.original+'```'
        self.assertEqual(submitted_source(self.original), self.original)
        self.assertEqual(submitted_source(fenced),self.original)
        for reply in ['Explanation\n'+fenced, fenced+'\n'+fenced, fenced[:-3], '```py\n\n```']:
            with self.assertRaisesRegex(ValueError, 'one complete Python file'):
                submitted_source(reply)

    def test_preservation_reference_requires_matching_plan_and_untouched_seed(self):
        exp = self.run_record.exp
        pool = exp.root/'pool'
        first, second = pool/'first',pool/'second'
        seed = first/'rounds/000/source'
        seed.mkdir(parents=True)
        second.mkdir()
        (seed/'app.py').write_text(self.original)
        (first/'seed_manifest.json').write_text(json.dumps({'source_sha256':exp.hashes(seed)}))
        for run in (first,second):
            (run/'frozen_plan.json').write_bytes(b'[]')
        seal = hashlib.sha256(b'[]').hexdigest()
        (second/'coding_origin.json').write_text(json.dumps({'parent':str(first)}))
        self.assertEqual(preservation_reference(second,exp,seal),seed.resolve())
        (first/'frozen_plan.json').write_bytes(b'[1]')
        self.assertIsNone(preservation_reference(second,exp,seal))
        (first/'frozen_plan.json').write_bytes(b'[]')
        (seed/'app.py').write_text('edited')
        self.assertIsNone(preservation_reference(second,exp,seal))
        (first/'coding_origin.json').write_text(json.dumps({'parent':str(second)}))
        self.assertIsNone(preservation_reference(second,exp,seal))

    def test_strategy_review_receives_agent_plan_before_any_source_submission(self):
        run = self.run_record
        run.retained = run.history[0]
        run.review_plan = True
        archive = run.exp.root/'other_run'
        prior = archive/'rounds/003/source'
        prior.mkdir(parents=True)
        (prior/'app.py').write_text('def render():\n    return "earlier"\n')
        other = dict(round=3, hashes=run.exp.hashes(prior), feature_passed=1, regressions_passed=0,
                     failures=[self.failures[1]])
        run.archived_grades = [(archive,other)]
        run.reference = {'app.py':'def render():\n    return "reference"\n'}
        plan = {'files':[{'path':'app.py', 'change':'Update the result.'}]}
        def respond(role, instruction, context, schema, limit):
            if role in ('diagnostician','trace_reviewer'):
                return self.approving_reply(role, instruction, context, schema, limit)
            if role == 'strategy_reviewer':
                self.assertEqual(context['proposed_plan'],plan)
                self.assertEqual(context['read_only_preservation_reference'],run.reference)
                comparison = context['other_graded_version']
                self.assertEqual(comparison['passes_only_in_other'],['F01'])
                self.assertEqual(comparison['passes_only_in_current'],[])
                self.assertEqual(comparison['outcomes'][0]['failed_in'],'current')
                self.assertIn('earlier',comparison['diff_from_current'])
                self.assertEqual((run.exp.app/'app.py').read_text(), self.original)
                return 'Consider the other cases as well.'
            self.assertEqual(role, 'coder')
            if schema:
                return plan
            self.assertEqual(context['local_strategy_review'], 'Consider the other cases as well.')
            return self.original.replace('old','new')
        run.ask.side_effect = respond
        run.calls = 0
        run.implement(1, self.failures)
        self.assertTrue((run.exp.root/'rounds/001/strategy_review.json').is_file())
        self.assertTrue((run.exp.root/'rounds/001/checkpoint_comparison.json').is_file())
        self.assertEqual(run.exp.hashes(prior), other['hashes'])
        self.assertEqual((run.exp.app/'app.py').read_text(), self.original.replace('old','new'))

    def test_reviewer_can_block_all_edits_after_an_earlier_case_is_approved(self):
        run = self.run_record

        def reject_second(role, instruction, context, schema, limit):
            reply = self.approving_reply(role, instruction, context, schema, limit)
            if role == 'trace_reviewer' and context['failure']['test'] == 'C01':
                return {'statement_explains_mismatch':False,'claims_match_trace':True,'decisive_event':'7','reason':'Insufficient causal evidence.'}
            return reply

        run.ask.side_effect = reject_second
        with self.assertRaisesRegex(ValueError, 'C01'):
            run.implement(1, self.failures)
        self.assertFalse(any(call.args[0] == 'coder' for call in run.ask.call_args_list))
        self.assertFalse((run.exp.root / 'rounds/001/trace_gate.json').exists())
        self.assertFalse(run.diagnosis_cache)
        self.assertEqual((run.exp.app / 'app.py').read_text(), self.original)
        # The next attempt can reuse only the approved case for this exact checkpoint.
        run.ask.side_effect = self.approving_reply
        run.ask.reset_mock()
        verified = run.diagnose(2)
        self.assertEqual([d['test'] for d in verified], ['F01', 'C01'])
        self.assertEqual(self.collect.call_count, 3)
        self.assertEqual(run.ask.call_count, 2)
        self.assertEqual(run.ask.call_args_list[0].args[2]['case']['test'], 'C01')
        for i, entry in enumerate(verified, 1):
            self.assertIn(f'rounds/{i:03d}/', entry['review_record'])
            review = json.loads((run.exp.root / entry['review_record']).read_text())['review']
            self.assertTrue(review['approved'])
