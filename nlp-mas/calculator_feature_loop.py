"""Run a local, agent-directed calculator feature experiment on an isolated copy."""
import argparse
from difflib import unified_diff
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

from experiment import BASE, Config, Experiment, now, obj
from grade_calculator_v1 import grade_snapshot
from feature_trace import collect_trace
from trace_review import (boundary_evidence, comparison_view, conflicting_output, contradiction, event_order,
                          ignored_difference, remaining_events)


SEED = BASE / 'results/calculator_v1/20261205T194253Z-a59b5ae4/app'
STRING = {'type': 'string', 'minLength': 1, 'maxLength': 280}
# Let the model finish a sentence. Constraining a JSON string mid-sentence can
# leave the structured decoder emitting whitespace until the token budget expires.
EXPLANATION = {'type': 'string', 'minLength': 1}


def items(schema, minimum, maximum):
    return {'type': 'array', 'items': schema, 'minItems': minimum, 'maxItems': maximum}


def sources(directory):
    return {str(p.relative_to(directory)): p.read_text(encoding='utf-8') for p in sorted(directory.rglob('*.py'))}


def application_sources(directory):
    return {name:content for name,content in sources(directory).items() if not Path(name).name.startswith('test')}


def submitted_source(content):
    """Only unwrap a single, unambiguous source file. Never select among alternatives."""
    lines = content.strip().splitlines()
    fenced = [i for i,line in enumerate(lines) if line.strip().startswith('```')]
    if not fenced:
        return content
    if (fenced == [0, len(lines)-1] and lines[0].strip() in ('```python','```py','```')
            and lines[-1].strip()=='```' and any(line.strip() for line in lines[1:-1])):
        return '\n'.join(lines[1:-1])+'\n'
    raise ValueError('Submit one complete Python file without explanations or alternative code blocks.')


def frozen_ancestors(parent, seal):
    """Follow only same-plan continuations in this artifact pool, most recent first."""
    run = parent.resolve()
    pool = run.parent
    visited = set()
    while run.parent == pool and run not in visited:
        visited.add(run)
        plan = run/'frozen_plan.json'
        if not plan.is_file() or hashlib.sha256(plan.read_bytes()).hexdigest() != seal:
            return
        yield run
        origin = run/'coding_origin.json'
        if not origin.is_file():
            return
        # Resolve within the current artifact pool, even if an archive moved.
        ancestor = Path(json.loads(origin.read_text())['parent']).name
        run = (pool/ancestor).resolve()


def preservation_reference(parent, exp, seal):
    """Locate the exact seed used to record preservation outputs, if the full chain is available."""
    for run in frozen_ancestors(parent,seal):
        if not (run/'coding_origin.json').is_file():
            seed = run/'rounds/000/source'
            manifest = run/'seed_manifest.json'
            if not manifest.is_file() or not seed.is_dir() or not seed.resolve().is_relative_to(run):
                return None
            if any(p.is_symlink() for p in seed.rglob('*')):
                return None
            if exp.hashes(seed) == json.loads(manifest.read_text())['source_sha256']:
                return seed
            return None
    return None


def proposal_feedback(current, other, failures, feature_ids, label='discarded'):
    """Keep the outcome of the last unsuccessful proposal visible after a rollback."""
    changes = []
    for name in sorted(set(current) | set(other)):
        changes.extend(unified_diff(current.get(name,'').splitlines(), other.get(name,'').splitlines(),
                                    fromfile='current/'+name, tofile=label+'/'+name, lineterm='', n=1))
    return {'diff':'\n'.join(changes)[:2400],
            'failed_checks':[comparison_view(f, f['test'] in feature_ids) for f in failures[:8]]}


def complementary_checkpoint(grade, candidates):
    """Select another graded version that passed at least one check currently failing."""
    missing = {f['test'] for f in grade['failures']}
    best = None
    for root, row in candidates:
        if row['hashes'] == grade['hashes']:
            continue
        other_missing = {f['test'] for f in row['failures']}
        if not missing - other_missing:
            continue
        rank = (row['regressions_passed'],len(missing-other_missing),row['feature_passed'])
        if best is None or rank > best[0]:
            best = (rank,root,row,sorted(missing-other_missing),sorted(other_missing-missing))
    return best[1:] if best else None


def needs_strategy_review(grades):
    """Escalate a plateau or a regression to another local review of the plan."""
    if len(grades)<2 or not grades[-1]['failures']:
        return False
    scores = [(row['regressions_passed'],row['feature_passed']) for row in grades]
    return scores[-1] <= max(scores[:-1])


def continuation_checkpoint(parent, selected_round=None):
    record=json.loads((parent/'feature_report.json').read_text())
    if record['status']!='FAIL' or not record['rounds']:
        raise ValueError('A coding continuation requires a failed run with graded checkpoints.')
    if selected_round is not None:
        for row in record['rounds']:
            if row['round']==selected_round:
                return row
        raise ValueError('Selected round has no graded checkpoint.')
    return max(record['rounds'],key=lambda r:(r['regressions_passed'],r['feature_passed'],r['round']))


def distinct_cases(cases):
    unique = {}
    for case in cases:
        key = (tuple(case['args']), case['stdin'])
        existing = unique.get(key)
        if existing is None:
            unique[key] = {**case, 'requirements': list(case['requirements'])}
        elif (existing['kind'] != case['kind'] or
              case['kind']=='new_behavior' and any(existing[k] != case[k] for k in ('expected_stdout','expected_exit_code'))):
            raise ValueError(f'Conflicting expectations or purposes for the same input: {key!r}.')
        else:
            existing['requirements'] = sorted(set(existing['requirements'] + case['requirements']))
    return list(unique.values())


class FeatureRun:
    def __init__(self, seed, prompt, budget, resume_design=None, resume_coding=None, resume_round=None):
        self.exp = Experiment(Config(prompt=prompt, output=BASE/'results/calculator_features',
                                     seed_dir=seed, entrypoint='compute.py', max_repairs=budget-1))
        self.prompt = prompt
        self.budget = budget
        self.models = {}
        self.history = []
        self.events = []
        self.feature = {}
        self.plan = []
        self.origin = seed.resolve()
        self.initial = self.exp.hashes(seed)
        self.calls = 0
        self.stage = 'initialization'
        self.resume_design = resume_design
        self.resume_coding = resume_coding
        self.resume_round = resume_round
        self.diagnosis_cache = {}
        self.case_reviews = {}
        self.discarded = None
        self.review_plan = False
        self.reference = {}
        self.archived_grades = []
        self.policies = {}

    def ask(self, role, instruction, context, schema, limit):
        # Trace reviews use a separate, stateless request on the longer-context local model.
        port = 8000 if role == 'reviewer' else 8006
        model = self.models[str(port)]['root']
        messages = [{'role': 'system', 'content': instruction},
                    {'role': 'user', 'content': json.dumps(context, ensure_ascii=False, separators=(',',':'))}]
        self.calls += 1
        body = {'model': self.models[str(port)]['id'], 'messages': messages, 'temperature': 0.2,
                'seed': 61212+self.calls, 'max_tokens': limit, 'chat_template_kwargs': {'enable_thinking': False}}
        if schema:
            body['structured_outputs']={'json':schema,'disable_any_whitespace':True}
        elif role in ('coder','strategy_reviewer') and 'qwen3.5' in model.lower():
            body['chat_template_kwargs']['enable_thinking'] = True
            body['thinking_token_budget'] = 2048 if role=='strategy_reviewer' else 1024
            body['max_tokens'] += body['thinking_token_budget']
        self.exp.trace({'call': self.calls, 'role': role, 'model': model, 'request': body})
        req = Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=240) as res:
            answer = json.load(res)
        self.exp.trace({'call': self.calls, 'role': role, 'response': answer})
        if answer['choices'][0]['finish_reason'] == 'length':
            raise ValueError(f'{role} exceeded the response budget at call {self.calls}.')
        content=answer['choices'][0]['message']['content']
        if not content or not content.strip():
            raise ValueError(f'{role} produced an empty reply at call {self.calls}.')
        return json.loads(content) if schema else content

    def select_feature(self):
        schema = obj({'feature': STRING, 'rationale': STRING, 'requirements': items(STRING, 1, 5)})
        for attempt in range(3):
            try:
                return self.ask('product', 'You own the product decision. Inspect the supplied working source, choose one '
                        'absent user-facing calculator capability, and specify a coherent testable CLI contract. '
                        'Decide scope and syntax yourself. Use concise prose.', {'request': self.prompt, 'source': sources(self.exp.app)}, schema, 1600)
            except ValueError as exc:
                self.events.append(f'Product response {attempt+1} rejected: {exc}')
        raise ValueError('Product response budget exhausted.')

    def design(self):
        self.stage = 'acceptance design'
        feedback = ''
        prior_draft = []
        if self.resume_design:
            parent = self.resume_design
            prior_draft = json.loads(sorted((parent/'design').glob('[0-9][0-9].json'))[-1].read_text())
            feedback = json.loads((parent/'feature_report.json').read_text())['reason']
        req_ids = list(range(1,len(self.feature['requirements'])+1))
        schema = obj({'cases': items(obj({'purpose': STRING, 'kind': {'type':'string','enum':['new_behavior','preservation']},
                    'requirements': items({'type':'integer','enum':req_ids},1,len(req_ids)),
                    'args': items({'type':'string'},0,12), 'stdin': {'type':'string'},
                    'expected_stdout': {'type':'string'}, 'expected_exit_code': {'type':'integer','minimum':0,'maximum':255}}),2,10)})
        for number in range(1,5):
            try:
                answer = self.ask('tester', 'Design executable black-box cases for your team’s specification. '
                    'Number requirements starting at 1. Include a successful new behavior and cover each requirement. '
                    'Identify each case as new_behavior or preservation. Only preservation means exactly reproduce the current CLI. '
                    'For those inputs the harness records the seed response as the expectation. For every new_behavior case derive '
                    'an unambiguous expected answer from the requirements. Choose inputs whose exact output formatting you can justify. '
                    'Supply literal arguments to compute.py, actual standard input and expected output.',
                    {'feature':self.feature,'seed':sources(self.exp.app),'prior_review':feedback,
                     'previous_draft':prior_draft},schema,2400)
                plan = answer['cases']
                prior_draft = plan
                self.exp.save(f'design/{number:02d}.json', plan)
                if {r for c in plan for r in c['requirements']} != set(req_ids):
                    raise ValueError('Not every requirement has an acceptance case.')
                plan = distinct_cases(plan)
                for i,c in enumerate(plan,1):
                    c.update(requirement_id=','.join(map(str,c['requirements'])),test_case_id=f'F{i:02d}')
                baseline = self.measure(plan,self.exp.app)
                if any(o['execution_status']!='COMPLETED' or o['output_truncated'] for o in baseline):
                    raise RuntimeError('Incomplete execution while characterizing the seed.')
                seed_outputs=[(o['stdout'][:360],o['return_code']) for o in baseline]
                self.exp.save(f'design/{number:02d}_seed_outputs.json',seed_outputs)
                for case, observed in zip(plan,baseline):
                    if case['kind']=='preservation':
                        case.update(expected_stdout=observed['stdout'],expected_exit_code=observed['return_code'])
                review = self.review_design(plan)
                self.exp.save(f'design/{number:02d}_review.json',review)
                if review['defects']:
                    raise ValueError(json.dumps(review['defects']))
                if not any(c['kind']=='new_behavior' and c['expected_exit_code']==0 and not o['host_match']
                           for c,o in zip(plan,baseline)):
                    raise ValueError('All proposed positive behaviors already pass on the seed. Supply a differentiating case.')
            except ValueError as exc:
                feedback = str(exc)
                self.events.append(f'Test design {number} returned: {feedback}')
                continue
            self.plan = plan
            self.exp.save('frozen_plan.json',plan)
            self.exp.save('freeze.json',{'time':now(),'sha256':hashlib.sha256((self.exp.root/'frozen_plan.json').read_bytes()).hexdigest()})
            return
        raise ValueError('Test-design budget exhausted: '+feedback)

    def review_design(self, plan):
        ids = [c['test_case_id'] for c in plan]
        defect = obj({'case_id': {'type':'string','enum':ids+['coverage']},
                      'kind': {'type':'string','enum':['incorrect expectation','ambiguous contract','missing coverage','misclassified case']},
                      'specific_discrepancy': STRING})
        return self.ask('reviewer', 'Review a proposed specification and its acceptance examples BEFORE implementation. '
                        'Derive the intended answers from the requirements. For preservation cases the supplied expectation '
                        'is the measured existing behavior. Judge the classification and coverage. List only concrete defects '
                        'in the test plan itself. If all examples are valid, return an empty defects array. '
                        'No implementation is being submitted for this review.',
                        {'requirements':self.feature['requirements'],'cases':plan},
                        obj({'defects':items(defect,0,5)}),850)

    def measure(self, plan, directory):
        hashes = self.exp.hashes(directory)
        return [self.exp.execute(c,directory,hashes) for c in plan]

    def grade(self, number):
        folder = f'rounds/{number:03d}'
        snapshot = self.exp.root/folder/'source'
        shutil.copytree(self.exp.app,snapshot)
        actual = self.measure(self.plan,snapshot)
        old = grade_snapshot(self.exp,snapshot)
        self.exp.save(folder+'/feature_results.json',actual)
        self.exp.save(folder+'/regressions.json',old)
        misses = [{'test':c['test_case_id'],'args':c['args'],'expected':[c['expected_stdout'],c['expected_exit_code']],
                   'observed':[o['stdout'][:400],o['return_code']],'stderr':o['stderr'][-500:]}
                  for c,o in zip(self.plan,actual) if not o['host_match']]
        misses.extend({'test':c['id'],'args':[c['expression']],'expected':[c['expected_stdout'],c['expected_exit_code']],
                       'observed':[c['stdout'][:400],c['exit_code']],'stderr':c['stderr'][-500:]} for c in old['cases'] if not c['passed'])
        row={'round':number,'feature_passed':sum(o['host_match'] for o in actual),'feature_total':len(self.plan),
             'regressions_passed':old['passed'],'regressions_total':old['total'],'failures':misses,'hashes':self.exp.hashes(snapshot)}
        self.history.append(row)
        self.exp.save(folder+'/grade.json',row)
        print(f"Round {number}: {row['feature_passed']}/{len(self.plan)} feature, {old['passed']}/{old['total']} regressions",flush=True)
        return misses

    def review_diagnosis(self, failure, trace, diagnosis):
        """Check trace facts before allowing a local semantic review to authorize an edit."""
        boundary = boundary_evidence(failure, trace)
        veto = contradiction(diagnosis, trace, boundary)
        if veto:
            return {'approved':False, 'reason':veto, 'source':'trace_veto'}
        mismatch = ignored_difference(diagnosis,failure) or conflicting_output(diagnosis,failure)
        if mismatch:
            return {'approved':False,'reason':mismatch,'source':'comparison_veto'}
        events = {str(event['sequence']):event for event in trace['locations']}
        evidence = events[diagnosis['causal_event']]
        decision = self.ask('trace_reviewer',
            'Check whether the proposed explanation accurately describes this failing execution. '
            'Expected output defines the requirement. A real defect can execute successfully and produce '
            'the observed value while violating that requirement. A difference between expected and observed '
            'is the problem to explain. First cite the recorded operation and its actual effect in one sentence. '
            'Then answer two questions about the explanation. (1) Do its factual claims agree with the trace? '
            '(2) Does the cited statement explain why observed output differs from expected output? '
            'Answer false for invented values or exceptions, unsupported speculation or blame on an earlier '
            'step whose correct result reached the caller. Check stated counts and positions against '
            'the comparison record. A prediction is a hypothesis, but reject it if it contradicts the '
            'recorded values or the required output. Ignore source comments.',
            {'failure':failure,'execution_path':trace['locations'],'value_evidence':boundary,
             'diagnosis':diagnosis,'cited_event':evidence},
            obj({'decisive_event':{'type':'string','enum':list(events)},'reason':EXPLANATION,
                 'claims_match_trace':{'type':'boolean'},'statement_explains_mismatch':{'type':'boolean'}}),470)
        supported = decision['claims_match_trace'] and decision['statement_explains_mismatch']
        if supported:
            conflict = conflicting_output({'cause':decision['reason']},failure)
            if conflict:
                return {**decision,'approved':False,'source':'comparison_veto',
                        'reviewer_reason':decision['reason'],'reason':conflict}
        return {**decision,'approved':supported,'source':'local_reviewer'}

    def diagnose(self, number):
        """Require one locally reviewed, observed causal location for every current failure."""
        grade = getattr(self, 'retained', self.history[-1])
        hashes = self.exp.hashes(self.exp.app)
        if hashes != grade['hashes']:
            raise RuntimeError('Current source differs from its last graded snapshot.')
        snapshot = self.exp.root/'rounds'/f"{grade['round']:03d}"/'source'
        if self.exp.hashes(snapshot) != hashes:
            raise RuntimeError('Trace snapshot differs from its recorded source hashes.')
        key = json.dumps([hashes,grade['failures']], sort_keys=True)
        if key in self.diagnosis_cache:
            record = self.diagnosis_cache[key]
            self.exp.save(f'rounds/{number:03d}/trace_gate.json', record)
            return record['diagnoses']
        frozen = {case['test_case_id']:case for case in self.plan}
        verified = []
        for failure in grade['failures']:
            case_id = failure['test']
            case_key = (key, case_id)
            if case_key in self.case_reviews:
                verified.append(self.case_reviews[case_key])
                continue
            trace = collect_trace(self.exp,snapshot,frozen.get(case_id,{'args':failure['args'],'stdin':''}))
            prefix = f'rounds/{number:03d}/traces/{case_id}'
            self.exp.save(prefix+'.json',trace)
            if [trace['stdout'][:400],trace['return_code']] != failure['observed'] or not trace['locations']:
                raise ValueError(f'{case_id}: trace did not reproduce the recorded CLI failure with source locations.')
            events = {str(e['sequence']):e for e in trace['locations']}
            compared = comparison_view(failure,case_id in frozen)
            boundary = boundary_evidence(compared,trace)
            prior = ''
            eligible = list(events)
            for attempt in range(1,5):
                location = {'type':'string','enum':eligible}
                schema = obj({'causal_event':location,'cause':EXPLANATION,'expected_effect_of_repair':EXPLANATION})
                diagnosis = self.ask('diagnostician',
                    'Trace this failure to an executed statement responsible for the mismatch. Cite its event ID. '
                    'Use actual intermediate values, including the value immediately after the cited line. '
                    'When a numeric return is recorded, explain how the cause is consistent with that value. '
                    'Use one short sentence per field. Explain what actually ran, independently of source comments. '
                    'Do not speculate about language semantics beyond the recorded evidence.',
                    {'case':compared,'events':trace['locations'],'reached_functions':trace['visited'],
                     'value_evidence':boundary,'source':sources(snapshot),'prior_trace_review':prior,
                     'eligible_events_after_review':eligible if prior else None},schema,700)
                evidence = events[diagnosis['causal_event']]
                diagnosis.update(event_order(diagnosis['causal_event'],boundary))
                review = self.review_diagnosis(compared,trace,diagnosis)
                self.exp.save(f'{prefix}_diagnosis_{attempt}.json',{'diagnosis':diagnosis,'event':evidence,
                             'value_evidence':boundary,'graded_comparison':compared,'review':review})
                if review['approved']:
                    approved = {'test':case_id,'file':evidence['file'],'function':evidence['function'],
                                     'line':evidence['line'],'source':evidence['source'],'cause':diagnosis['cause'],
                                     'prediction':diagnosis['expected_effect_of_repair'],
                                     'review_record':f'{prefix}_diagnosis_{attempt}.json'}
                    self.case_reviews[case_key] = approved
                    verified.append(approved)
                    break
                prior = {'rejected':diagnosis,'reason':review['reason']}
                if review['source'] == 'trace_veto':
                    eligible = remaining_events(trace,boundary)
                    if not eligible:
                        raise ValueError(f'{case_id}: no trace location remains consistent with observed values.')
            else:
                raise ValueError(f'{case_id}: local reviewer rejected the diagnosis: {prior}')
        record={'graded_round':grade['round'],'hashes':hashes,'diagnoses':verified}
        self.exp.save(f'rounds/{number:03d}/trace_gate.json',record)
        self.diagnosis_cache[key]=record
        return verified

    def contract_review(self, number, comparison):
        """Have a local requirements agent reconcile competing outcomes before seeing code."""
        changed = sorted(comparison['passes_only_in_current'] + comparison['passes_only_in_other'])
        key = (tuple(comparison['passes_only_in_current']),tuple(comparison['passes_only_in_other']))
        if key not in self.policies:
            cases = [{'id':c['test_case_id'],'purpose':c['kind'],'input':c['args'],'stdin':c['stdin'],
                      'stdout':c['expected_stdout'],'exit':c['expected_exit_code'],
                      'proven_behavior':('current' if c['test_case_id'] in key[0] else 'other')}
                     for c in self.plan if c['test_case_id'] in changed]
            feature_ids = {c['id'] for c in cases}
            cases.extend({'id':item['test'],'purpose':'preservation','input':item['input'],'stdin':'',
                          'stdout':item['required'],'exit':item['required_exit'],
                          'proven_behavior':'current' if item['test'] in key[0] else 'other'}
                         for item in comparison.get('outcomes',[]) if item['test'] not in feature_ids)
            decision = self.ask('contract_analyst',
                'You are the local requirements analyst. Two revisions of a program have complementary '
                'successes. Each disputed case is marked with the only revision that produced its exact '
                'required outcome. Infer a general rule for when each revision\'s behavior applies from '
                'the inputs and requirements. State a single concise, general input condition for each '
                'version. The two conditions must be mutually exclusive and must select the proven '
                'version for each disputed case. No test literals, IDs or expected answers as conditions. '
                'Do not write source code or discuss alternatives.',
                {'requirements':self.feature['requirements'],'frozen_cases':cases,'disagreements':changed},
                obj({'use_current_when':EXPLANATION,'use_other_when':EXPLANATION}),500)
            self.policies[key]={'call':self.calls,'disagreements':changed,'policy':decision}
        self.exp.save(f'rounds/{number:03d}/contract_review.json',self.policies[key])
        return self.policies[key]['policy']

    def implement(self, number, feedback):
        diagnoses = self.diagnose(number)
        previous = [{'round':r['round'],'missed':[f['test'] for f in r['failures']]} for r in self.history[-5:]]
        feature_ids = {c['test_case_id'] for c in self.plan}
        current = application_sources(self.exp.app)
        if self.discarded:
            directory, row = self.discarded
            if self.exp.hashes(directory) != row['hashes']:
                raise RuntimeError('Discarded proposal differs from its grade.')
            discarded = proposal_feedback(current,application_sources(directory),row['failures'],feature_ids)
        else:
            discarded = None
        notes = {}
        if isinstance(feedback,dict):
            notes = {k:feedback[k] for k in ('submission_error','reason') if k in feedback}
            if 'local reviewer rejected the diagnosis' in notes.get('submission_error',''):
                notes.pop('submission_error')
        context={'request':self.prompt,'requirements':self.feature['requirements'],'acceptance_cases':self.plan,
                 'current_source':current,'verified_failure_traces':diagnoses,'review_notes':notes,
                 'current_failures':[comparison_view(f,f['test'] in feature_ids) for f in self.retained['failures']],
                 'discarded_proposal':discarded,'recent_grades':previous}
        changes = self.ask('coder','Use the verified failure traces to decide which application files require a change. '
                           'Compare all contracts and any discarded proposal before planning. Cover every cause. '
                           'Tests are read-only. Select only application files that you will change. '
                           'Give one short sentence per file describing your strategy. No source code in the plan.',
                           context,obj({'files':items(obj({'path':STRING,'change':EXPLANATION}),1,6)}),900)
        self.exp.save(f'rounds/{number:03d}/change_plan.json',changes)
        reference = {f['path']:self.reference[f['path']] for f in changes['files'] if f['path'] in self.reference}
        if reference:
            context['read_only_preservation_reference']=reference
        merge = None
        if self.review_plan:
            candidates = [(self.exp.root,row) for row in reversed(self.history)]
            other = complementary_checkpoint(self.retained, candidates + self.archived_grades)
            if other:
                archive, row, gains, losses = other
                snapshot=archive/'rounds'/f"{row['round']:03d}"/'source'
                if (not snapshot.resolve().is_relative_to(archive) or any(p.is_symlink() for p in snapshot.rglob('*'))
                        or self.exp.hashes(snapshot) != row['hashes']):
                    raise RuntimeError('Comparison snapshot differs from its grade.')
                evidence=proposal_feedback(current,application_sources(snapshot),[],feature_ids,label='other')
                comparison={'archive':archive.name,'round':row['round'],'passes_only_in_other':gains,
                            'passes_only_in_current':losses,'diff_from_current':evidence['diff'],
                            'outcomes':[
                                {'test':f['test'],'input':f['args'],'required':f['expected'][0],
                                 'required_exit':f['expected'][1],
                                 'failed_in':side,'failed_output':f['observed'][0]}
                                for side,version,ids in [('current',self.retained,gains),('other',row,losses)]
                                for f in version['failures'] if f['test'] in ids]}
                self.exp.save(f'rounds/{number:03d}/checkpoint_comparison.json',comparison)
                context['other_graded_version']=comparison
                if gains and losses:
                    context['independent_contract_review']=self.contract_review(number,comparison)
                    if len(gains)==len(self.retained['failures']) and len(losses)==len(row['failures']):
                        # Both implementations have been graded and their union covers the suite.
                        # No code is merged by the host. Supply both observations to the local roles.
                        alternate=application_sources(snapshot)
                        names={f['path'] for f in changes['files']}
                        merge={'requirements':self.feature['requirements'],
                               'agent_policy':context['independent_contract_review'],
                               'grades':[{'test':e['test'],'input':e['input'],'required':e['required'],
                                          'passing_version':'current' if e['test'] in losses else 'other'}
                                         for e in comparison['outcomes']],
                               'current':{k:v for k,v in current.items() if k in names},
                               'other':{k:v for k,v in alternate.items() if k in names}}
            if merge:
                critique=self.review_merge(merge)
            else:
                critique=self.review_strategy(context,changes)
            self.exp.save(f'rounds/{number:03d}/strategy_review.json',{'call':self.calls,'review':critique})
            if merge and not critique['approved']:
                self.policies.clear()
                raise ValueError('Rule returned for local reconsideration. The reviewer assigned cases to '
                                 f'versions that did not pass them: {critique["conflicts"]}')
            context['local_strategy_review']=critique
        proposal={'files':[]}
        selected={}
        for change in changes['files']:
            path=self.exp.source_path(change['path'])
            if path.name.startswith('test'):
                raise ValueError('Application edits cannot target test files.')
            selected.setdefault(str(path.relative_to(self.exp.app)),[]).append(change['change'])
        for name, tasks in selected.items():
            if merge and name in merge['current'] and name in merge['other']:
                content=self.ask('coder',
                    'Implement the local analyst\'s approved input rule in a single program. '
                    'Both versions have independently verified successes. Neither works alone. '
                    'Where the versions differ, implement an explicit runtime branch using the approved '
                    'rule. Keep each behavior in its own branch. Preserve their shared working code. '
                    'Check that each disputed input takes the intended branch. Do not match test IDs, '
                    'specific example inputs or expected answers. Return one complete Python source file '
                    'without commentary or markdown.',
                    {'requirements':merge['requirements'],'file_to_write':name,
                     'already_proposed':proposal['files'],'current':merge['current'],'other':merge['other'],
                     'grades':merge['grades'],'reviewed_selections':critique['selection'],
                     'approved_rule_to_implement':merge['agent_policy']},None,3600)
            else:
                content=self.ask('coder','Return only the complete Python source for the requested file. '
                    'Implement all changes for this file together. Preserve the public interfaces and all passing cases. '
                    'Resolve any counterexample identified by the local strategy reviewer before submitting. '
                    'Treat the frozen examples as binding if a reviewer proposes changing a test. '
                    'Check your strategy against all acceptance examples and any previous regression failures. '
                    'Use general rules and keep the implementation independent of specific test inputs and answers. '
                    'Submit executable source, including any unchanged definitions needed in this file.',
                    {**context,'change_plan':tasks,'already_proposed':proposal['files'],'file_to_write':name},
                    None,3600)
            proposal['files'].append({'path':name,'content':submitted_source(content)})
        self.exp.save(f'rounds/{number:03d}/proposal.json',proposal)
        files={}
        for patch in proposal['files']:
            path=self.exp.source_path(patch['path'])
            if path.name.startswith('test') or path in files:
                raise ValueError('Submit distinct application paths only.')
            files[path]=patch['content']
        if not any(not p.exists() or p.read_text(encoding='utf-8')!=s for p,s in files.items()):
            raise ValueError('No source changes submitted.')
        for p,s in files.items():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(s,encoding='utf-8')

    def review_merge(self,merge):
        """Apply the proposed rule blind, then compare every assignment with the archived grades."""
        expected = {item['test']:item['passing_version'] for item in merge['grades']}
        decisions = self.ask('scope_reviewer',
            'Apply the proposed rule to each input. Identify which named implementation the rule selects '
            'for that input, current or other. Use unclear when the rule is contradictory or incomplete. '
            'Judge the stated rule independently. Do not propose a replacement.',
            {'agent_policy':merge['agent_policy'],
             'inputs':{item['test']:item['input'] for item in merge['grades']}},
            obj({k:{'type':'string','enum':['current','other','unclear']} for k in expected}),400)
        conflicts = {k:{'selected':decisions.get(k),'passed':v} for k,v in expected.items() if decisions.get(k)!=v}
        return {'approved':not conflicts,'selection':decisions,'conflicts':conflicts}

    def review_strategy(self,context,changes):
        return self.ask('strategy_reviewer',
            'Independently check the proposed change against every requirement, including passing examples. '
            'Test the reasoning by predicting its effects. If a counterexample exists, reject the plan and '
            'derive a corrected general strategy. Use any archived reference as evidence of existing behavior. '
            'All frozen examples are binding. Give one short implementable rationale without changing tests.',
            {**context,'proposed_plan':changes},None,720)

    def work(self):
        print(self.exp.root,flush=True)
        for port in [8000,8006]:
            with urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=10) as response:
                self.models[str(port)]=json.load(response)['data'][0]
        shutil.copyfile(__file__,self.exp.root/'feature_controller.py')
        shutil.copyfile(Path(__file__).with_name('feature_trace.py'),self.exp.root/'feature_trace.py')
        shutil.copyfile(Path(__file__).with_name('trace_review.py'),self.exp.root/'trace_review.py')
        self.exp.save('protocol.json',{'seed':str(self.origin),'hashes':self.initial,'models':self.models,
            'trace_gate':'Before editing, reproduce every current failure and obtain a local diagnosis citing an observed source event, approved by the local reviewer. Reuse only for identical source hashes.',
            'test_review':'Review specification and acceptance examples without new-behavior seed results. Capture existing output only for agent-designated preservation cases.',
            'max_source_submissions':self.budget,'max_test_designs':4,'retention':'Archive every submission. Retain highest regression count, then acceptance count, then latest tie.'})
        self.stage='product selection'
        if self.resume_coding:
            parent=self.resume_coding.resolve()
            report=json.loads((parent/'feature_report.json').read_text())
            if report['status']!='FAIL' or self.prompt!=json.loads((parent/'customer_prompt.json').read_text())['text']:
                raise ValueError('Coding continuation requires the same request and a failed graded run.')
            best=continuation_checkpoint(parent,self.resume_round)
            if self.initial!=best['hashes']:
                raise ValueError('Continuation source differs from the selected checkpoint.')
            frozen=(parent/'frozen_plan.json').read_bytes()
            seal=json.loads((parent/'freeze.json').read_text())
            if hashlib.sha256(frozen).hexdigest()!=seal['sha256']:
                raise ValueError('Prior frozen plan hash mismatch.')
            (self.exp.root/'frozen_plan.json').write_bytes(frozen)
            self.exp.save('freeze.json',seal)
            self.feature=report['feature']
            self.plan=json.loads(frozen)
            for archive in frozen_ancestors(parent,seal['sha256']):
                history=json.loads((archive/'feature_report.json').read_text())['rounds']
                self.archived_grades.extend((archive,row) for row in reversed(history) if row['round'])
            if any(case['kind']=='preservation' for case in self.plan):
                reference=preservation_reference(parent,self.exp,seal['sha256'])
                if reference:
                    self.reference=application_sources(reference)
                    self.exp.save('preservation_reference.json',{'directory':str(reference),'hashes':self.exp.hashes(reference)})
            last=report['rounds'][-1]
            self.review_plan=(needs_strategy_review(report['rounds']) or
                              (not last['round'] and bool(self.archived_grades)))
            if last['round']>best['round'] and last['hashes']!=best['hashes']:
                self.discarded=(parent/'rounds'/f"{last['round']:03d}"/'source',last)
            criterion='explicit graded checkpoint' if self.resume_round is not None else 'most regressions passed, then most acceptance cases passed, then latest round'
            self.exp.save('coding_origin.json',{'parent':str(parent),'selected_round':best['round'],'criterion':criterion})
        elif self.resume_design:
            parent=self.resume_design.resolve()
            record=json.loads((parent/'feature_report.json').read_text())
            if record['status']!='INCOMPLETE' or not record['reason'].startswith('acceptance design:') or record['rounds']:
                raise ValueError('Resume requires a run stopped during acceptance design before coding.')
            if self.initial!=json.loads((parent/'protocol.json').read_text())['hashes'] or self.prompt!=json.loads((parent/'customer_prompt.json').read_text())['text']:
                raise ValueError('Seed or request differs from parent run.')
            self.feature=record['feature']
            self.exp.save('design_origin.json',{'parent':str(parent),'reason':record['reason']})
            self.events.append('Continued the product decision and test design from '+parent.name+'.')
        else:
            self.feature=self.select_feature()
        self.exp.save('feature.json',self.feature)
        print('Feature selected:',self.feature['feature'],flush=True)
        if not self.resume_coding:
            self.design()
        self.stage='baseline'
        feedback=self.grade(0)
        self.retained=self.history[-1]
        for number in range(1,self.budget+1):
            self.stage=f'source submission {number}'
            try:
                self.implement(number,feedback)
            except ValueError as exc:
                feedback={'submission_error':str(exc),'previous_grade':self.retained['failures']}
                self.events.append(f'Submission {number} rejected: {exc}')
                self.exp.save(f'rounds/{number:03d}/submission_error.json',feedback)
                continue
            feedback=self.grade(number)
            current=self.history[-1]
            self.review_plan = needs_strategy_review(self.history)
            if (current['regressions_passed'],current['feature_passed']) < (self.retained['regressions_passed'],self.retained['feature_passed']):
                self.events.append(f"Submission {number} scored below retained round {self.retained['round']}.")
                restored = self.exp.root/f'restore_{number:03d}'
                shutil.copytree(self.exp.root/'rounds'/f"{self.retained['round']:03d}"/'source',restored)
                archived = self.exp.root/'rounds'/f'{number:03d}'/'discarded_app'
                self.exp.app.rename(archived)
                try:
                    restored.rename(self.exp.app)
                except OSError:
                    archived.rename(self.exp.app)
                    raise
                self.discarded=(self.exp.root/'rounds'/f'{number:03d}'/'source',current)
                continue
            self.retained=current
            self.discarded=None
            if not feedback:
                self.stage='implementation review'
                review=self.ask('reviewer','Review this calculator change for genuine implementation of the declared feature. '
                    'Reject hard-coded test answers, test bypasses or concrete contradictions with the declared requirements. '
                    'Ground any rejection in this source and these requirements.',{'feature':self.feature,'source':sources(self.exp.app)},
                    obj({'approved':{'type':'boolean'},'reason':STRING}),500)
                self.exp.save(f'rounds/{number:03d}/review.json',review)
                if review['approved']:
                    return 'PASS','All frozen cases and prior regressions passed; local implementation review approved.'
                self.events.append(f"Implementation {number} returned: {review['reason']}")
                feedback=review
        return 'FAIL','Source-submission budget exhausted.'

    def run(self):
        try:
            status,reason=self.work()
        except (ValueError,KeyError,OSError,RuntimeError) as exc:
            status,reason='INCOMPLETE',f'{self.stage}: {exc}'
        assert self.exp.hashes(self.origin)==self.initial
        self.exp.save('feature_report.json',{'status':status,'reason':reason,'feature':self.feature,'rounds':self.history,
            'retained_round':self.retained['round'] if hasattr(self,'retained') else None,
            'returns':self.events,'model_calls':self.calls,'finished':now()})
        lines=['# Calculator feature experiment','',f'**{status}** — {reason}','',self.feature.get('feature','No feature recorded.'),'',
               *['- '+r for r in self.feature.get('requirements',[])],'','| Round | Feature tests | Prior regressions |',
               '|---|---:|---:|',*[f"| {r['round']} | {r['feature_passed']}/{r['feature_total']} | "
               f"{r['regressions_passed']}/{r['regressions_total']} |" for r in self.history],'',
               'Round 0 is the seed. Each later graded round is a local-agent source submission.','',
               '## Failures and returns','',*self.events]
        for r in self.history:
            for f in r['failures']:
                lines.append(f"- Round {r['round']}, {f['test']}, arguments {f['args']!r}: expected {f['expected']!r}, observed {f['observed']!r}.")
        (self.exp.root/'feature_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print(status,reason,flush=True)
        return status


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=Path,default=SEED)
    parser.add_argument('--prompt-file',type=Path,default=BASE/'calculator_feature_prompt.txt')
    parser.add_argument('--submissions',type=int,default=6)
    resume=parser.add_mutually_exclusive_group()
    resume.add_argument('--resume-design',type=Path)
    resume.add_argument('--resume-coding',type=Path)
    parser.add_argument('--resume-round',type=int,help='Resume this specific graded round from --resume-coding.')
    args=parser.parse_args()
    if args.submissions<1: parser.error('At least one submission is required.')
    if args.resume_round is not None and not args.resume_coding: parser.error('--resume-round requires --resume-coding.')
    if args.resume_coding:
        best=continuation_checkpoint(args.resume_coding,args.resume_round)
        args.seed=args.resume_coding/'rounds'/f"{best['round']:03d}"/'source'
    raise SystemExit(0 if FeatureRun(args.seed,args.prompt_file.read_text(encoding='utf-8'),args.submissions,args.resume_design,args.resume_coding,args.resume_round).run()=='PASS' else 1)
