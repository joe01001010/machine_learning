"""Run the rideshare cohort on the frozen console and file contract in WSL."""
import argparse
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from experiment import BASE, ROLES, Config, Experiment, tool, text_schema
from rideshare_sessions import session

SCENARIOS = [
    ('S001', 'lockout'), ('S001', 'login_retry'), ('S002', 'pricing'),
    ('S003', 'selection'), ('S004', 'distance'), ('S005', 'normal'), ('S005', 'fixture'),
    ('S006', 'fare'), ('S006', 'floor'), ('S007', 'independent_totals'), ('S008', 'survey'),
    ('S009', 'unrated'), ('S009', 'averages'), ('S010', 'five'), ('S011', 'files')]


class RideExperiment(Experiment):
    def __init__(self, intake, candidate, frozen_plan=None, seed_dir=None, max_repairs=3, *,
                 model='builder', endpoint='http://127.0.0.1:8000/v1/chat/completions', output=None):
        self.intake_dir = intake.resolve()
        self.candidate = candidate
        self.frozen_plan = frozen_plan
        super().__init__(Config(prompt=(BASE/'rideshare_v1_requirements.txt').read_text(),
            output=output or BASE/'results/rideshare_v1', seed_dir=seed_dir or BASE/'rideshare_v1', language='c',
            entrypoint='rideshare.c', test_seed_first=True, max_repairs=max_repairs, timeout=2, max_tokens=2048,
            max_model_calls=max(200, 30*(1+max_repairs)),
            endpoints=[endpoint] * 4, shared_model=model))

    def intake(self):
        self.requirements = json.loads((self.intake_dir/'requirements.json').read_text())
        for name in ('requirements.json', 'requirements_sources.json'):
            shutil.copyfile(self.intake_dir/name, self.root/name)
        shutil.copytree(self.intake_dir/'requirements_review', self.root/'requirements_review')
        self.save('intake_origin.json', {'directory': str(self.intake_dir)})
        self.report['requirements_source_excerpts_completed'] = len(json.loads((self.root/'requirements_sources.json').read_text()))

    def design_tests(self):
        if self.frozen_plan:
            plan = json.loads(self.frozen_plan.read_text())
            if hashlib.sha256(json.dumps(plan['tests'],sort_keys=True).encode()).hexdigest() != plan['sha256']:
                raise ValueError('Frozen plan hash mismatch')
            self.tests = plan['tests']
            self.save('test_plan.json', plan)
            self.save('test_plan_origin.json', {'file': str(self.frozen_plan.resolve())})
            return
        values = {}
        def choose(base_fare, miles, ratings):
            values.update(base=base_fare, miles=miles, scores=ratings)
            return values
        self.agent(ROLES[1], 'session_design',
            lambda: {'requirements': self.requirements, 'session_types': SCENARIOS,
                     'instruction': 'Choose concrete test inputs shared by these session templates. Use varied ratings to reveal cross-organization contamination.'},
            lambda: [tool('choose_session_data', 'Supply concrete prices, fractional distance and four distinct survey scores for the predeclared cases.',
                {'base_fare': {'type':'integer','minimum':1,'maximum':5},
                 'miles': {'type':'number','enum':[5.5, 7.5, 9.5]},
                 'ratings': {'type':'array','minItems':4,'maxItems':4,'uniqueItems':True,
                             'items':{'type':'integer','minimum':1,'maximum':5}}}, choose)],
            lambda: bool(values), allow_questions=False)
        identifiers = {r['source_id']: r['requirement_id'] for r in self.requirements}
        for source, kind in SCENARIOS:
            rid = identifiers[source]
            tid = f'{rid}-T{1 + sum(t["requirement_id"] == rid for t in self.tests):02}'
            miles = values['miles'] if kind == 'distance' else 10
            minutes = math.floor(miles*1.2)
            durations = range(minutes, math.floor(miles*1.5)+1) if kind == 'normal' else [minutes]
            expected = [session(kind, miles, n, values['base'], values['scores']) for n in durations]
            self.tests.append({'requirement_id':rid,'test_case_id':tid,'scenario':kind,
                'args':[] if kind == 'normal' else ['--test-minutes',str(minutes)],
                'stdin':expected[0]['stdin'],'expected_stdout':expected[0]['expected_stdout'],
                'expected_exit_code':0,'allowed_stdout':[e['expected_stdout'] for e in expected],
                'expected_files':expected[0]['files'] if kind == 'files' else {}})
        self.save('test_plan.json', {'tests':self.tests, 'sha256':hashlib.sha256(json.dumps(self.tests,sort_keys=True).encode()).hexdigest()})

    def execute(self, test, snapshot, hashes):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)/'app'
            work.mkdir()
            program = work/'program'
            shutil.copy2(snapshot/'program',program)
            observed = self.process([str(program), *test['args']], work, test['stdin'])
            files = {}
            for name in test['expected_files']:
                path = work/name
                if path.is_file() and not path.is_symlink():
                    files[name] = path.read_bytes()[:32000].decode(errors='replace')
        stdout = observed['stdout']
        diff = list(difflib.unified_diff(test['expected_stdout'].splitlines(),stdout[:24000].splitlines(),n=1))
        match = stdout in test['allowed_stdout'] and files == test['expected_files']
        observed.update(host_match=match and observed['return_code']==0 and not observed['output_truncated'],
            execution_id=f"{snapshot.parent.name}-{test['test_case_id']}", requirement_id=test['requirement_id'],
            test_case_id=test['test_case_id'], source_sha256=hashes, observed_files=files, difference=diff[:24])
        if len(stdout)>24000:
            observed['stdout']=stdout[:24000]
            observed['output_truncated']=True
        return observed

    def verify(self, test, execution):
        detail = 'Frozen transcript, exit status and designated report-file comparison.'
        if not execution['host_match']:
            detail = json.dumps({'exit':execution['return_code'], 'diff':execution['difference'][:12],
                                 'missing_files':sorted(set(test['expected_files'])-set(execution['observed_files']))})
        return {'verdict':'PASS' if execution['host_match'] else 'FAIL', 'criteria_justified':True,
                'explanation':detail,
                'source':'host_comparison'}

    def coding(self, number, feedback):
        if number == 2 and self.candidate and self.candidate.is_file():
            shutil.copyfile(self.candidate,self.source_path('rideshare.c'))
            return 'Supervisor-assisted repair submitted for test-agent execution.'
        path = self.source_path('rideshare.c')
        lines = path.read_text().splitlines()
        noncomments = {i:s for i,s in enumerate(lines,1) if s.strip() and not s.strip().startswith(('*','/'))}
        submitted = []
        def edit(edits):
            updated = lines[:]
            for row in sorted(edits,key=lambda x:x['line'],reverse=True):
                i = row['line']-1
                updated[i:i+1] = row['replacement']
            if updated == lines:
                raise ValueError('Submit a source change.')
            path.write_text('\n'.join(updated)+'\n', encoding='utf-8')
            submitted.append(True)
            return {'submitted':True}
        self.agent(ROLES[2], 'repair_source',
            lambda: {'source_lines':noncomments,'failed_requirements':sorted({f.get('requirement_id','build') for f in feedback}),
                     'failure_evidence': [dict(test=f.get('test_case_id'), detail=f.get('assessment',{}).get('explanation',f.get('stderr','')))
                                          for f in feedback],
                     'requirements':self.requirements,'instruction':'Repair real defects with surgical line replacements. Preserve all other source. Keep stable prompts. Print organization name directly after Current Ride Information. Use --test-minutes N. Reports go to current directory.'},
            lambda:[tool('edit_lines','Replace numbered C lines, supplying all edits for one candidate.',
                {'edits':{'type':'array','minItems':1,'maxItems':20,'items':{'type':'object','required':['line','replacement'],
                'properties':{'line':{'type':'integer','minimum':1,'maximum':len(lines)},
                'replacement':{'type':'array','items':text_schema()}}}}}, edit)],lambda:bool(submitted),allow_questions=False)
        return 'Local coder submitted line edits.'

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('intake',type=Path)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--frozen-plan',type=Path)
    p.add_argument('--seed-dir', type=Path)
    p.add_argument('--max-repairs', type=int, default=3)
    args=p.parse_args()
    run=RideExperiment(args.intake,args.candidate,args.frozen_plan,args.seed_dir,args.max_repairs)
    print(run.root,flush=True)
    raise SystemExit(0 if run.run()['status']=='PASS' else 1)
