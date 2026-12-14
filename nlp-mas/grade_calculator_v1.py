"""Grade the calculator's public CLI on fixed cases, using the experiment runner."""
import argparse
import json
from pathlib import Path
import tempfile

from experiment import BASE, Config, Experiment


# These hand-calculated expectations stay outside the agents' working directory.
# Each tuple supplies an observable behavior, an unseen input and its exact answer.
CASES = (
    ('addition', '14+19', '33'),
    ('negative subtraction', '11 - 27', '-16'),
    ('zero operand', '83*0', '0'),
    ('multiplication', '13*11', '143'),
    ('exact integer quotient', '28/7', '4'),
    ('proper fraction', '3/16', '0.1875'),
    ('improper fraction', '27/8', '3.375'),
    ('negative fraction', '(1-4)/8', '-0.375'),
    ('multiplication precedence', '19-3*5', '4'),
    ('division precedence', '16+6/2', '19'),
    ('nested grouping', '2*(7+(13-9))', '22'),
    ('left associative subtraction', '23-8-4', '11'),
    ('left associative division', '48/4/3', '4'),
    ('equal precedence across operators', '32/8*3', '12'),
    ('mixed whitespace', ' ( 8 +  7 ) *2 ', '30'),
    ('zero quotient formatting', '0/12', '0'),
    ('exact decimal arithmetic', '1/10+2/10', '0.3'),
    ('large exact integer quotient', '18014398509481986/2', '9007199254740993'),
)


def grade_snapshot(experiment, directory):
    """Return observed CLI evidence. Each case runs in its own disposable copy."""
    directory = Path(directory)
    hashes = experiment.hashes(directory)
    results = []
    for index, (behavior, expression, answer) in enumerate(CASES, 1):
        expected = answer + '\n'
        case = {'test_case_id': f'C{index:02}', 'requirement_id': behavior,
                'args': [expression], 'stdin': '', 'expected_exit_code': 0,
                'expected_stdout': expected}
        observed = experiment.execute(case, directory, hashes)
        # The calculator contract requires exactly one native line ending.
        passed = (observed['execution_status'] == 'COMPLETED' and
                  not observed['output_truncated'] and observed['return_code'] == 0 and
                  observed['stdout'].replace('\r\n', '\n') == expected)
        results.append({'id': case['test_case_id'], 'behavior': behavior,
                        'expression': expression, 'expected_stdout': expected,
                        'expected_exit_code': 0, 'stdout': observed['stdout'],
                        'stderr': observed['stderr'][:2000], 'exit_code': observed['return_code'],
                        'execution_status': observed['execution_status'],
                        'output_truncated': observed['output_truncated'], 'passed': passed})
    successful = sum(case['passed'] for case in results)
    return {'suite': 'calculator_v1_cli_v1', 'entrypoint': experiment.entrypoint,
            'source_sha256': hashes, 'passed': successful, 'total': len(results),
            'case_accuracy': successful / len(results), 'cases': results}


def _grade_rounds(experiment, root, rows):
    grades = []
    for row in rows:
        number = row['round']
        snapshot = root / 'rounds' / f'{number:03d}' / 'source'
        grade = grade_snapshot(experiment, snapshot)
        if grade['source_sha256'] != row['source_sha256']:
            raise ValueError(f'Archived source differs from round {number} evidence')
        grades.append({'round': number, 'source_stage': row['source_stage'], **grade})
    return {'suite': 'calculator_v1_cli_v1', 'rounds': grades}


def grade_run(experiment):
    """Grade the exact source archived for each round, including the seed."""
    report = _grade_rounds(experiment, experiment.root, experiment.report['rounds'])
    experiment.save('independent_grades.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('source', nargs='?', type=Path, help='Source directory (defaults to calculator_v1)')
    source.add_argument('--run-dir', type=Path, help='Regrade archived source from a finished calculator_v1 run')
    parser.add_argument('--output', type=Path, help='Save the full per-case JSON report here')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        if args.run_dir:
            manifest = json.loads((args.run_dir / 'manifest.json').read_text(encoding='utf-8'))
            if (manifest['entrypoint'] != 'compute.py' or not manifest.get('calculator_basic_reference')
                    or not manifest.get('test_seed_first')):
                parser.error('--run-dir requires a seed-first calculator_v1 run using the basic reference')
            experiment = Experiment(Config(prompt='Grade archived calculator CLI', output=Path(scratch),
                                           entrypoint='compute.py', timeout=manifest.get('timeout', 5),
                                           python_entry_function=manifest.get('python_entry_function')))
            rows = json.loads((args.run_dir / 'report.json').read_text(encoding='utf-8'))['rounds']
            report = _grade_rounds(experiment, args.run_dir, rows)
            args.output = args.output or args.run_dir / 'independent_grades.json'
        else:
            experiment = Experiment(Config(prompt='Grade calculator CLI', output=Path(scratch),
                                           seed_dir=args.source or BASE / 'calculator_v1', entrypoint='compute.py'))
            if not (experiment.app / 'compute.py').is_file():
                parser.error('The source directory must contain compute.py')
            report = grade_snapshot(experiment, experiment.app)
    raw = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(raw, encoding='utf-8')
        if args.run_dir:
            print(f"Graded {len(report['rounds'])} archived rounds. Report: {args.output}")
        else:
            print(f"{report['passed']}/{report['total']} cases passed. Report: {args.output}")
    else:
        print(raw, end='')


if __name__ == '__main__':
    main()
