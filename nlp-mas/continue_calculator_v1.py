"""Continue a calculator evaluation with recorded regression failures visible to the coder."""
import argparse
import hashlib
import json

from pathlib import Path

from experiment import BASE, Config, Experiment
from grade_calculator_v1 import grade_snapshot


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


class CalculatorContinuation(Experiment):
    def __init__(self, previous, max_repairs, endpoint, model, proposed_source=None):
        self.proposed_source = proposed_source
        self.previous = previous.resolve()
        prior = read_json(self.previous / 'report.json')
        last = prior['rounds'][-1]
        self.prior_round = last['round']
        ancestor = self.previous / 'continuation.json'
        prior_repairs = (read_json(ancestor).get('repairs_before_run', read_json(ancestor)['parent_round'])
                         if ancestor.exists() else 0)
        seed = self.previous / 'rounds' / f'{self.prior_round:03d}' / 'source'
        prompt = read_json(self.previous / 'customer_prompt.json')['text']
        super().__init__(Config(prompt=prompt, output=BASE / 'results' / 'calculator_v1',
            seed_dir=seed, entrypoint='compute.py', test_seed_first=True, calculator_basic_reference=True,
            shared_model=model, endpoints=[endpoint] * 4, max_repairs=max_repairs, max_tokens=2048,
            max_model_calls=100 + 100 * max_repairs))
        if self.hashes(self.app) != last['source_sha256']:
            raise ValueError('The parent snapshot differs from its recorded source hashes.')
        (self.root / 'continuation_source.py').write_bytes(Path(__file__).read_bytes())
        self.save('continuation.json', {'parent_run': prior['run_id'], 'parent_round': self.prior_round,
            'repairs_before_run': prior_repairs + self.prior_round,
            'grading': 'Failed independent cases are disclosed to the coder after each evaluation.'})

    def intake(self):
        self.requirements = read_json(self.previous / 'requirements.json')
        self.save('requirements.json', self.requirements)

    def design_tests(self):
        plan = read_json(self.previous / 'test_plan.json')
        self.tests = plan['tests']
        self.plan_hash = plan['sha256']
        if hashlib.sha256(json.dumps(self.tests, sort_keys=True).encode()).hexdigest() != self.plan_hash:
            raise ValueError('The saved tests differ from the frozen test plan.')
        self.save('test_plan.json', plan)

    def additional_feedback(self, snapshot, row):
        grade = grade_snapshot(self, snapshot)
        self.save(f"rounds/{row['round']:03d}/calculator_regressions.json", grade)
        print(f"Calculator regression grade: {grade['passed']}/{grade['total']}", flush=True)
        failures = [case for case in grade['cases'] if not case['passed']]
        if not failures:
            return []
        feedback = {'kind': 'CALCULATOR_REGRESSION', 'failed_cases': failures,
            'instruction': ('Use fractions.Fraction for exact arithmetic throughout compute(node), including integer '
                            'leaves. Preserve its numeric return value. Format the final fraction only at the CLI, '
                            'using exact decimal conversion for terminating results. Avoid float '
                            'conversions. These implementation decisions are approved. Submit the repair for testing.')}
        self.save(f"rounds/{row['round']:03d}/regression_feedback.json", feedback)
        return [feedback]

    def verify(self, test, execution):
        # These exact expectations were approved before the original test plan froze.
        # The test agent still invokes each case, and the host grades its recorded output.
        if execution['execution_status'] != 'COMPLETED' or execution['output_truncated']:
            return super().verify(test, execution)
        return {'verdict': 'PASS' if execution['host_match'] else 'FAIL', 'criteria_justified': True,
                'source': 'host_comparison', 'explanation': 'Compared recorded stdout and exit status with the frozen expectation.'}

    def coding(self, number, feedback):
        if number != 1 or self.proposed_source is None:
            return super().coding(number, feedback)
        proposed = self.proposed_source.read_text(encoding='utf-8')
        compile(proposed, 'compute.py', 'exec')
        self.write_file('compute.py', proposed, 'replace')
        return 'Supervisor-submitted formatter sent to the test agent for execution.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous_run', type=Path)
    parser.add_argument('--max-repairs', type=int, default=5)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8000/v1/chat/completions')
    parser.add_argument('--model', default='builder')
    parser.add_argument('--proposed-source', type=Path, help='Grade a supervisor-supplied first repair before further coder turns')
    args = parser.parse_args()
    run = CalculatorContinuation(args.previous_run, args.max_repairs, args.endpoint, args.model, args.proposed_source)
    return 0 if run.run()['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
