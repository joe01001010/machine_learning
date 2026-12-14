"""Continue on failed independent checks with a separate, immutable frozen-suite gate."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.request import urlopen

from grade_rideshare_v1 import grade
from interface_review import review_draft
from local_repair_search import evaluate, generality_review
from run_rideshare_v1 import RideExperiment
from source_repair import anchored_source


def missed_patterns(case):
    stdout=case.get('observed_stdout','')
    files=case.get('observed_files',{})
    return {'required_stdout':[p for p in case['stdout'] if not re.search(p,stdout)],
            'forbidden_stdout':[p for p in case['forbidden'] if re.search(p,stdout)],
            'required_file_patterns':{name:[p for p in patterns if not re.search(p,files.get(name,''))]
                                      for name,patterns in case['files'].items()}}


def feedback(case):
    stdout=case.get('observed_stdout','')
    return {'case':case['label'],'input_lines':case['stdin'].splitlines(),'arguments':case['args'],
            'exit_code':case.get('exit_code'),'unmet_assertions':missed_patterns(case),
            'observed_stdout_start':stdout[:2400],'observed_stdout_end':stdout[-500:],
            'observed_report_files':case.get('observed_files',{}),
            'objective':'Resolve the failing check for general inputs. Preserve all passing sessions.'}


def score(run, number, source):
    result=evaluate(run,number,source)
    suite=grade(run,run.root/'rounds'/f'{number:03d}'/'source')
    run.save(f'rounds/{number:03d}/independent.json',suite)
    result['extra_hits']=[c['label'] for c in suite['cases'] if c['passed']]
    return result,suite


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent',type=Path)
    cli.add_argument('--rounds',type=int, default=24)
    cli.add_argument('--endpoint',default='http://127.0.0.1:8006/v1/chat/completions')
    cli.add_argument('--model',default='local-coder')
    args=cli.parse_args()
    ref=args.parent.resolve()
    before=json.loads((ref/'autonomous_results.json').read_text())
    retained=before['retained_round']
    seed=ref/'rounds'/f'{retained:03d}'/'source'
    best=(seed/'rideshare.c').read_bytes()
    if best!=(ref/'app/rideshare.c').read_bytes():
        raise ValueError('Parent copy differs from its retained checkpoint.')
    run=RideExperiment(ref,None,ref/'test_plan.json',seed,args.rounds,model=args.model,endpoint=args.endpoint)
    run.intake()
    run.design_tests()
    with urlopen(args.endpoint.split('/v1/')[0]+'/v1/models',timeout=20) as response:
        models=json.load(response)
    run.save('local_models.json',models)
    run.reasoning_model=any('qwen3.5' in m['root'].lower() for m in models['data'])
    for name in ('independent_repair.py','source_repair.py','interface_review.py','local_repair_search.py','grade_rideshare_v1.py'):
        shutil.copyfile(Path(__file__).with_name(name),run.root/name)
    parent,suite=score(run,0,best)
    if parent['passed']!=len(run.tests):
        raise ValueError('The starting copy did not reproduce its complete frozen-suite pass.')
    print(run.root,flush=True)
    print('Starting scores:',parent['passed'],len(parent['extra_hits']),flush=True)
    settings={'parent_run':ref.name,'parent_retained_round':retained,'budget':args.rounds,
              'starting_sha256':hashlib.sha256(best).hexdigest(),'frozen_plan_sha256':json.loads((ref/'test_plan.json').read_text())['sha256'],
              'feedback_checks':[c['label'] for c in suite['cases'] if not c['passed']]}
    run.save('paired_settings.json',settings)
    history=[{**parent,'accepted':True,'parent':None}]
    seen={hashlib.sha256(best).digest()}
    returns=Counter()
    memory=[]
    calls=0
    reason='round limit'
    for number in range(1,args.rounds+1):
        failures=[c for c in suite['cases'] if not c['passed']]
        if not failures:
            break
        for retry in range(8):
            calls+=1
            target=failures[(number-1+retry)%len(failures)]
            try:
                draft,plan=anchored_source(run,best.decode(),parent,memory,calls,0,'',
                    check_interfaces=True,supplied_feedback=feedback(target))
                candidate,audit=review_draft(run,best.decode(),draft,plan,calls)
                folder=run.root/'interface_reviews'/f'{number:03d}-{calls:04d}'
                folder.mkdir(parents=True)
                (folder/'coder_draft.c').write_bytes(draft)
                (folder/'reviewed.c').write_bytes(candidate)
                run.save(folder.relative_to(run.root)/'review.json',audit)
                plan['interface_review']=str(folder.relative_to(run.root))
                if hashlib.sha256(candidate).digest() in seen:
                    raise ValueError('Duplicate of an already graded source.')
                break
            except ValueError as err:
                memory.append({'proposal_error':str(err)})
        else:
            reason='proposal retries exhausted'
            break
        seen.add(hashlib.sha256(candidate).digest())
        returns[target['label']]+=1
        trial,graded=score(run,number,candidate)
        valid=trial['build'] and trial['passed']==len(run.tests) and set(parent['extra_hits'])<=set(trial['extra_hits'])
        if valid:
            review=generality_review(run,best.decode(),candidate.decode(),number)
            trial['shortcut_review']=review
            valid=not review['fixture_shortcut']
        row={**trial,'parent':parent['round'],'accepted':valid,'plan':plan,'target':target['label']}
        history.append(row)
        run.save(f'rounds/{number:03d}/decision.json',row)
        memory.append({'diagnosis':plan['diagnosis'],'accepted':valid,'target':target['label'],
                       'lost_frozen_cases':sorted(set(parent['hits'])-set(trial['hits'])),
                       'lost_independent_cases':sorted(set(parent['extra_hits'])-set(trial['extra_hits'])),
                       'compiler':trial['diagnostic'][:450],'independent_passed':len(trial['extra_hits'])})
        if valid:
            parent,best,suite=row,candidate,graded
        print(f"Round {number}: {trial['passed']}/{len(run.tests)}, {len(trial['extra_hits'])}/{graded['total']}; retained {parent['round']}",flush=True)
        if len(parent['extra_hits'])==suite['total']:
            break
    if len(parent['extra_hits'])==suite['total']:
        reason='both suites passed'
    run.source_path('rideshare.c').write_bytes(best)
    run.save('paired_results.json',{'history':history,'retained_round':parent['round'],
             'proposal_attempts':calls,'targeted_returns':dict(returns),'stop_reason':reason})


if __name__=='__main__':
    main()
