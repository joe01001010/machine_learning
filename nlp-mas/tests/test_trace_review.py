from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calculator_feature_loop import FeatureRun
from trace_review import (agrees_with_display, boundary_evidence, comparison_view, conflicting_output, contradiction,
                          ignored_difference, numeric_return, remaining_events)


class TraceReviewTests(unittest.TestCase):
    def setUp(self):
        self.failure = {'expected': ['6.333333333333333', 0], 'observed': ['6.33333333333333', 0]}
        self.trace = {'locations': [
            dict(file='app.py', function='compute', event='line', sequence=244, detail='n=3'),
            dict(file='app.py', function='compute', event='return', sequence=253,
                 detail='return Fraction(19, 3); n=3'),
            dict(file='app.py', function='main', event='line', sequence=254,
                 detail='x=Fraction(19, 3), y=2'),
            dict(file='app.py', function='main', event='line', sequence=255, detail='x=6.33333333333333'),
        ]}
        self.run_record = FeatureRun.__new__(FeatureRun)
        self.run_record.ask = Mock(return_value={'statement_explains_mismatch':True, 'claims_match_trace':True,
                                                'decisive_event':'255', 'reason':'Recorded.'})
        self.diagnosis = {'causal_event':'255', 'stage':'after_return', 'witness':'253'}

    def test_correct_result_disallows_upstream_blame_before_model_can_approve(self):
        diagnosis = dict(self.diagnosis, causal_event='244', cause='Wrong tokenization.')
        review = self.run_record.review_diagnosis(self.failure, self.trace, diagnosis)
        self.assertFalse(review['approved'])
        self.assertIn('Fraction(19, 3)', review['reason'])
        self.run_record.ask.assert_not_called()

    def test_wrong_result_disallows_downstream_blame(self):
        self.failure.update(expected=['7', 0])
        review = self.run_record.review_diagnosis(self.failure, self.trace, self.diagnosis)
        self.assertFalse(review['approved'])
        self.run_record.ask.assert_not_called()
        earlier = dict(self.diagnosis, causal_event='244', stage='before_or_at_return')
        self.assertTrue(self.run_record.review_diagnosis(self.failure, self.trace, earlier)['approved'])

    def test_vetoed_locations_cannot_be_repeated_on_retry(self):
        boundary = boundary_evidence(self.failure, self.trace)
        self.assertEqual(remaining_events(self.trace, boundary), ['254', '255'])
        self.failure.update(expected=['7', 0])
        boundary = boundary_evidence(self.failure, self.trace)
        self.assertEqual(remaining_events(self.trace, boundary), ['244', '253'])
        self.assertEqual(remaining_events(self.trace, None), ['244', '253', '254', '255'])

    def test_assignment_that_already_has_incorrect_value_rules_out_later_blame(self):
        self.trace['locations'][2]['source'] = 'rounded = convert(x)'
        self.trace['locations'][3].update(source='display(rounded)',detail="x=Fraction(19, 3), rounded=Decimal('6.33333333333333')")
        evidence = boundary_evidence(self.failure,self.trace)
        self.assertEqual(evidence['divergent_assignment'], '254')
        self.assertEqual(remaining_events(self.trace, evidence), ['254'])
        review = self.run_record.review_diagnosis(self.failure,self.trace,self.diagnosis)
        self.assertFalse(review['approved'])
        self.run_record.ask.assert_not_called()
        self.trace['locations'][3]['source'] = 'display(unrelated)'
        self.assertNotIn('divergent_assignment',boundary_evidence(self.failure,self.trace))

    def test_display_string_already_differs_before_a_later_operation(self):
        self.trace['locations'][2]['source'] = 'out = render(x)'
        self.trace['locations'][3].update(source='out = out.strip()', detail="out='6.33333333333333'")
        evidence = boundary_evidence(self.failure, self.trace)
        self.assertEqual(evidence['value_before_use'], "out='6.33333333333333'")
        self.assertEqual(remaining_events(self.trace,evidence), ['254'])
        self.trace['locations'][3]['detail'] = "out='6.3333333333333300'"
        self.assertNotIn('divergent_assignment',boundary_evidence(self.failure,self.trace))

    def test_claim_about_expected_or_actual_output_must_match_the_grade(self):
        for claim in ['the expected value 6.', 'The observed output was 6.33', 'actual result is -1']:
            self.assertIsNotNone(conflicting_output({'cause':claim}, self.failure))
        for claim in ['expected output of 6.333333333333333', 'expected output 15 digits',
                      'the expected value 6.333...', 'observed output 6.33333333333333']:
            self.assertIsNone(conflicting_output({'cause':claim}, self.failure))

    def test_bad_event_stage_or_witness_never_reaches_model(self):
        for invalid in (dict(causal_event='1'), dict(witness='244'), dict(stage='before_or_at_return')):
            review = self.run_record.review_diagnosis(self.failure, self.trace, {**self.diagnosis, **invalid})
            self.assertFalse(review['approved'])
        self.run_record.ask.assert_not_called()

    def test_counts_use_displayed_digits_and_zero_based_index(self):
        compared = comparison_view({'expected':['-4.1200\n',0],'observed':['-4.12\n',0]},True)
        self.assertEqual(compared['comparison']['expected_decimal_places'],4)
        self.assertEqual(compared['comparison']['observed_decimal_places'],2)
        for claim in ['2 decimal places instead of the expected 7.',
                      'The observed output has 1 fractional digit.',
                      'The mismatch at index 6 indicates extra text.',
                      'The expected string contains 2 digits after the decimal.']:
            reply = self.run_record.review_diagnosis(compared,self.trace,dict(self.diagnosis,cause=claim))
            self.assertFalse(reply['approved'])
            self.assertEqual(reply['source'],'comparison_veto')
        self.run_record.ask.assert_not_called()
        for claim in ['2 decimal places instead of the expected 4.',
                      'The mismatch at index 5 begins at the first missing digit.',
                      'The precision setting is 8 significant digits.',
                      '2 decimal places instead of the expected 6 characters.',
                      '2 decimal places instead of the expected 4.125.']:
            self.assertIsNone(conflicting_output({'cause':claim},compared))
        self.assertIsNone(comparison_view({'expected':['unavailable',1],
                                           'observed':['1',0]},True)['comparison']['expected_decimal_places'])

    def test_reviewer_cannot_override_grade_with_incorrect_counts(self):
        self.run_record.ask.return_value['reason']='The expected output has 1 decimal place.'
        reply = self.run_record.review_diagnosis(self.failure,self.trace,self.diagnosis)
        self.assertFalse(reply['approved'])
        self.assertIn('15 decimal places',reply['reason'])
        self.assertIn('1 decimal place',reply['reviewer_reason'])

    def test_local_reviewer_must_confirm_facts_and_verdict(self):
        self.assertTrue(self.run_record.review_diagnosis(self.failure, self.trace, self.diagnosis)['approved'])
        for explains, consistent in [(False, True), (True, False), (False, False)]:
            self.run_record.ask.return_value = {'statement_explains_mismatch':explains, 'claims_match_trace':consistent}
            self.assertFalse(self.run_record.review_diagnosis(self.failure, self.trace, self.diagnosis)['approved'])

    def test_no_inference_without_a_numeric_output_carried_to_caller(self):
        for observed in (['Error', 1], ['6', 0], ['NaN', 0], ['Infinity', 0]):
            self.assertIsNone(boundary_evidence(dict(self.failure, observed=observed), self.trace))
        self.trace['locations'][2]['detail'] = 'x=Fraction(19, 30)'
        self.assertIsNone(boundary_evidence(self.failure, self.trace))
        self.assertIsNone(contradiction(self.diagnosis, self.trace, None))

    def test_scalar_parser_and_display_comparison(self):
        for value, expected in [('Fraction(1, 0)', None), ('None', None), ('-1', Fraction(-1)),
                                ("Decimal('-0.25')", Fraction(-1, 4)), ('1+1', None)]:
            self.assertEqual(numeric_return({'event':'return','detail':'return '+value}), expected)
        self.assertTrue(agrees_with_display(Fraction(-2, 3), '-0.67'))
        self.assertFalse(agrees_with_display(Fraction(-2, 3), '-0.66'))
        self.assertFalse(agrees_with_display(Fraction(11, 10), '1'))

    def test_ignore_only_what_the_acceptance_grader_ignores(self):
        raw = {'expected':['4.123',0], 'observed':['4.12\r\n',0]}
        compared = comparison_view(raw, True)
        self.assertEqual(compared['observed'], ['4.12',0])
        self.assertEqual(compared['comparison']['first_different_index'], 4)
        self.assertEqual(raw['observed'], ['4.12\r\n',0])
        for cause in ['Extra newline', 'Missing line ending', r'Print adds \n']:
            diagnosis = dict(self.diagnosis, cause=cause)
            review = self.run_record.review_diagnosis(compared, self.trace, diagnosis)
            self.assertEqual(review['source'], 'comparison_veto')
            self.assertFalse(review['approved'])
            self.assertIsNone(ignored_difference(diagnosis, comparison_view(raw, False)))
            doubled = dict(raw, observed=['4.12\n\n', 0])
            self.assertIsNone(ignored_difference(diagnosis, comparison_view(doubled, True)))
        self.run_record.ask.assert_not_called()
