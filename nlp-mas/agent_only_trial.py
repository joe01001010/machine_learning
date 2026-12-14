"""Run an agent-only trial, preserving every scored model submission and its parent."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import urllib.request

from grade_rideshare_v1 import grade
from local_repair_search import chat, compact, evaluate, functions, generality_review
from run_rideshare_v1 import RideExperiment
from source_repair import anchored_source, parse_quoted_edits, propose_source
from interface_review import review_draft


def diagnose(run, source, witness, prior, attempt):
    spans = functions(source)
    if witness.get('emitters'):
        names=witness['emitters'][:1]
        return {'functions':names,'diagnosis':witness['first_edit']}
    properties = {
        'functions': {'type':'array','minItems':1,'maxItems':3,'items':{'type':'string','enum':list(spans)}},
        'diagnosis': {'type':'string','maxLength':300}}
    schema = {'type':'object','required':list(properties),'properties':properties,'additionalProperties':False}
    task = ('Audit specifically the target requirement. Identify the cause using actual source and execution evidence. '
            'Select all functions needed for one coherent, minimal fix. Follow the input and state across functions. '
            'Preserve preceding output that already matches. Give one concise sentence explaining the fix.')
    result = chat(run,task,'Source:\n'+compact(source)+
                  '\nPrevious outcomes:\n'+json.dumps(prior)[-1600:]+'\nWitness:\n'+json.dumps(witness),attempt,340,schema)
    return json.loads(result)


def propose(run, source, plan, evidence, attempt):
    spans = functions(source)
    names = list(dict.fromkeys(plan['functions']))
    excerpt = '\n\n'.join(compact(source[a:b]) for name,(a,b) in spans.items() if name in names)
    declarations = compact(source[:min(a for a,b in spans.values())])
    prompt = ('Reference declarations (already present):\n'+declarations+
              '\nFunctions selected for editing:\n'+excerpt+'\nTarget requirement and evidence:\n'+json.dumps(evidence)+
              '\nRepair objective:\n'+plan['diagnosis'])
    raw = chat(run,'Implement the repair. Return only the complete new C definitions of the selected functions. '
               'Keep the original signatures compatible with existing callers, except main may receive its standard arguments. '
               'If you need a new global declaration or include, put it before the functions. Do not repeat the supplied header. '
               'Use runtime data for all behavior. Preserve the interactive protocol and exact whitespace. '
               'Avoid unrelated rewrites. Output a single C code block, no explanation.',prompt,attempt,2900)
    if not raw:
        raise ValueError('Model returned an empty candidate')
    blocks=re.findall(r'```(?:c|C|cpp)?[ \t]*\n(.*?)```',raw,re.S)
    code='\n'.join(blocks) if blocks else raw.strip()
    generated=functions(code)
    edits=[]
    replaced=[]
    for name,(a,b) in generated.items():
        if name in names:
            edits.append((*spans[name],code[a:b]))
            replaced.append(name)
    if not edits:
        raise ValueError('Model did not supply a complete selected function')
    prefix=code[:min(generated[name][0] for name in replaced)].strip()
    if prefix and 'typedef struct' not in prefix and '```' not in prefix:
        first=min(a for a,b in spans.values())
        edits.append((first,first,prefix+'\n\n'))
    for a,b,repl in sorted(edits,reverse=True):
        source=source[:a]+repl+source[b:]
    return source.encode(),replaced


def witness_for(run, parent, index, source, attempt):
    f=dict(parent['failures'][index % len(parent['failures'])])
    test=next(t for t in run.tests if t['test_case_id']==f['case'])
    f['expected_stdout_tail']=test['expected_stdout'][-850:]
    f['expected_files']=test['expected_files']
    d=f['output']
    f['first_differing_lines']={'expected':repr(d['expected_line']), 'observed':repr(d['observed_line'])}
    if not d['expected_line'] and d['observed_line']:
        f['format_observation']='A blank line was expected at this position.'
    elif not d['observed_line'] and d['expected_line']:
        f['format_observation']='Actual output has an empty line or ends here.'
    f['other_session_arguments']=sorted({tuple(t['args']) for t in run.tests})
    requirement=next(r['text'] for r in run.requirements if r['requirement_id']==test['requirement_id'])
    reference=test['expected_stdout']
    prior=d['context'].splitlines()[-2:]
    expected=d['expected_next'].splitlines()
    observed=d['actual_next'].splitlines()
    spans=functions(source)
    weights={}
    for name,(a,b) in spans.items():
        literal_lines=set()
        for s in re.findall(r'"(?:\\.|[^"\\])*"', compact(source[a:b])):
            try:
                literal_lines.update(ast.literal_eval(s).splitlines())
            except (ValueError,SyntaxError):
                pass
        weights[name]=sum(4 for s in (d['expected_line'],d['observed_line']) if s and s in literal_lines)
        weights[name]+=sum(1 for s in prior+observed[:2] if s and s in literal_lines)
    ranked=sorted(weights,key=weights.get,reverse=True)
    if expected and observed and observed[0] in expected[1:3]:
        missing='\n'.join(expected[:expected.index(observed[0])])
        goal=('Insert exactly '+('one empty line' if not missing else 'a line containing '+repr(missing)+
              ' computed from runtime data')+' after '+repr(prior[-1] if prior else '')+' and before '+repr(observed[0])+'. Preserve every other existing line.')
    else:
        goal=('Immediately after '+repr(prior[-1] if prior else '')+', the conditional output was '+repr(d['observed_line'])+
              '; required output is '+repr(d['expected_line'])+'. Correct the condition or data for this case while preserving all already-correct behavior.')
    numeric=all(re.fullmatch(r'[\d.\t +$-]+',d[k] or 'x') for k in ('expected_line','observed_line'))
    # Differentiate positional output defects from incorrect state that feeds output.
    localized=bool(weights[ranked[0]] and not numeric and (expected or observed))
    if localized and attempt%4!=0:
        wanted=d['expected_line']
        occurrences=list(dict.fromkeys(line for line in reference.splitlines() if wanted and wanted in line and line!=wanted))
        return {'first_edit':goal, 'emitters':ranked[:1],'expected_neighborhood':d['context']+d['expected_next'][:100],
                'observed_neighborhood':d['context']+d['actual_next'][:100],
                'related_output_using_same_value':occurrences[:4],
                'target_requirement':requirement,
                'rule': 'Use existing state; example strings are data, never constants.'}
    if numeric and f['args']:
        flags=[v for v in f['args'] if v.startswith('--')]
        matches=[r['text'] for r in run.requirements if any(v in r['text'] for v in flags)]
        if matches:
            requirement=' '.join(matches)
    return {'target_requirement':requirement,'command_arguments':f['args'],'session_input':f['stdin'],
            'expected_line':d['expected_line'],'observed_line':d['observed_line'],
            'context':d['context'],'expected_tail':reference[-750:],
            'file_differences':f.get('files',{}),'expected_files':test['expected_files']}


def recover_reviewed_proposal(run, number):
    candidate=(run.root/'rounds'/f'{number:03d}'/'source'/'rideshare.c').read_bytes()
    for folder in sorted((run.root/'interface_reviews').glob(f'{number:03d}-*'),reverse=True):
        if (folder/'reviewed.c').read_bytes()!=candidate:
            continue
        if (folder/'plan.json').is_file():
            return candidate,json.loads((folder/'plan.json').read_text())
        # Older archives store the exact coder message, feedback case and patch in the trace.
        attempt_id=int(folder.name.split('-')[1])
        with (run.root/'trace.jsonl').open() as stream:
            for row in map(json.loads,stream):
                messages=row.get('request',{}).get('messages',[])
                if not messages or not messages[0]['content'].startswith('You are maintaining'):
                    continue
                attempt_id-=1
                if attempt_id==0:
                    edits=parse_quoted_edits(row['response']['choices'][0]['message']['content'])
                    target=json.JSONDecoder().raw_decode(messages[1]['content'].split('\nTest agent feedback\n',1)[1])[0]
                    return candidate,{'diagnosis':edits['cause'],'functions':[e['section'] for e in edits['edits']],
                                      'feedback_cases':[target['case']],'interface_review':str(folder.relative_to(run.root))}
    raise ValueError('Unable to identify the archived proposal for the unfinished decision')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path)
    p.add_argument('--from-retained',action='store_true',
                   help='Start a new trial from the completed baseline run\'s retained source.')
    p.add_argument('--rounds',type=int,default=35)
    p.add_argument('--endpoint',default='http://127.0.0.1:8006/v1/chat/completions')
    p.add_argument('--model',default='local-coder')
    p.add_argument('--edit-mode',choices=['interface','traced','anchored','full-source','function'],default='anchored',
                   help='Choose quoted edits, numbered ranges, or function replacements.')
    p.add_argument('--resume',type=Path,help='Continue the archived trial without erasing previous submissions.')
    p.add_argument('--close-pilot',metavar='REASON',
                   help='Finalize the completed submissions of a stopped pilot and record why it ended.')
    args=p.parse_args()
    if args.close_pilot and not args.resume:
        p.error('--close-pilot requires --resume')
    ref=args.baseline.resolve()
    seed=ref/'rounds/000/source'
    lineage=None
    if args.from_retained:
        prior=json.loads((ref/'autonomous_results.json').read_text())
        retained=prior['retained_round']
        seed=ref/'rounds'/f'{retained:03d}'/'source'
        if (seed/'rideshare.c').read_bytes()!=(ref/'app/rideshare.c').read_bytes():
            raise ValueError('Archived retained source and retained application differ.')
        lineage={'parent_run':ref.name,'parent_retained_round':retained,
                 'prior_submissions':len(prior['history'])-1,
                 'prior_proposals':prior['proposal_attempts'],'prior_passed':prior['history'][retained]['passed']}
    if args.resume:
        archive=args.resume.resolve(strict=True)
        manifest=json.loads((archive/'manifest.json').read_text())
        if (manifest['run_id'] != archive.name or archive.parent != ref.parent or
            manifest['shared_model'] != args.model or
            (archive/'test_plan.json').read_bytes()!=(ref/'test_plan.json').read_bytes()):
            raise ValueError('Resume requires the matching results archive, model and frozen test plan.')
        if (archive/'autonomous_results.json').is_file():
            print('Grading already completed:', archive)
            return
        settings=archive/'repair_settings.json'
        previous_mode=json.loads(settings.read_text())['edit_mode'] if settings.is_file() else 'function'
        if previous_mode!=args.edit_mode:
            raise ValueError('Use the same --edit-mode as the archived trial: '+previous_mode)
    if args.resume:
        with TemporaryDirectory() as scratch:
            run=RideExperiment(ref,None,ref/'test_plan.json',seed,args.rounds,model=args.model,
                               endpoint=args.endpoint,output=Path(scratch))
        run.root=archive
        run.app=run.root/'app'
        run.requirements=json.loads((run.root/'requirements.json').read_text())
        run.tests=json.loads((run.root/'test_plan.json').read_text())['tests']
        if (run.root/'rounds/000/source/rideshare.c').read_bytes()!=(seed/'rideshare.c').read_bytes():
            raise ValueError('Seed mismatch.')
    else:
        run=RideExperiment(ref,None,ref/'test_plan.json',seed,args.rounds,model=args.model,endpoint=args.endpoint)
        run.intake()
        run.design_tests()
        run.save('repair_settings.json',{'edit_mode':args.edit_mode,'round_limit':args.rounds})
        if lineage:
            run.save('continuation.json',lineage)
    run.continuation=bool(lineage)
    print(run.root,flush=True)
    with urllib.request.urlopen(args.endpoint.split('/v1/')[0]+'/v1/models',timeout=10) as response:
        models=json.load(response)
        if not args.resume:
            run.save('local_models.json',models)
        run.reasoning_model=any('qwen3.5' in m['root'].lower() for m in models['data'])
    if not args.close_pilot:
        shutil.copyfile(__file__,run.root/('repair_pipeline_resumed.py' if args.resume else 'repair_pipeline.py'))
        shutil.copyfile(Path(__file__).with_name('local_repair_search.py'),
                        run.root/('repair_evaluator_resumed.py' if args.resume else 'repair_evaluator.py'))
        if args.edit_mode!='function':
            shutil.copyfile(Path(__file__).with_name('source_repair.py'),run.root/'source_repair.py')
            shutil.copyfile(Path(__file__).with_name('runtime_feedback.py'),run.root/'runtime_feedback.py')
            if args.edit_mode=='interface':
                shutil.copyfile(Path(__file__).with_name('interface_review.py'),run.root/'interface_review.py')
    best=(seed/'rideshare.c').read_bytes()
    parent=evaluate(run,0,best,replay=bool(args.resume))
    history=[{**parent,'parent':None,'accepted':True}]
    seen={hashlib.sha256(best).digest()}
    memory=[]
    broken=None
    stalls=0
    calls=0
    if args.resume:
        trace=run.root/'trace.jsonl'
        if trace.is_file():
            with trace.open() as logged:
                for line in logged:
                    messages=json.loads(line).get('request',{}).get('messages',[])
                    if messages and messages[0]['content'].startswith(
                            ('Implement the repair.','Act as the developer','You are maintaining')):
                        calls+=1
        for file in sorted((run.root/'rounds').glob('*/decision.json')):
            row=json.loads(file.read_text())
            blob=(file.parent/'source/rideshare.c').read_bytes()
            seen.add(hashlib.sha256(blob).digest())
            history.append(row)
            # A legacy reviewer had a binary veto without supporting literal evidence.
            if (not row['accepted'] and row.get('review',{}).get('fixture_shortcut')
                and row.get('review',{}).get('reason')=='SHORTCUT' and row['parent']==parent['round']):
                review_file=file.parent/'review_recheck.json'
                if review_file.is_file():
                    audit=json.loads(review_file.read_text())
                else:
                    audit=generality_review(run,best.decode(),blob.decode(),row['round'])
                    run.save(review_file.relative_to(run.root),audit)
                row['accepted']=not audit['fixture_shortcut']
                row['recheck']=audit
            stalls=(0 if row['accepted'] and (row['passed']>parent['passed'] or row['progress']>parent['progress']+.03)
                    else stalls+1)
            memory.append({'score':row['passed'],'retained':row['accepted'],'plan':row['plan'],
                           'diagnostic':row['diagnostic'][:500],
                           'loss_of_passing_cases':sorted(set(parent['hits'])-set(row['hits'])),
                           'change_in_transcript_score':round(row['progress']-parent['progress'],3)})
            if row.get('review'):
                memory[-1]['shortcut_review']=row['review']
            if row['accepted']:
                parent,best=row,blob
    print('Seed:',parent['passed'],'/',len(run.tests),flush=True)
    limit=len(history)-1 if args.close_pilot else args.rounds
    for number in range(len(history),limit+1):
        if not parent['failures']:
            break
        pending=(args.resume and args.edit_mode=='interface' and
                 (run.root/'rounds'/f'{number:03d}'/'executions.json').is_file())
        for retry in range(8):
            if pending:
                changed,plan=recover_reviewed_proposal(run,number)
                digest=hashlib.sha256(changed).digest()
                names=plan['functions']
                break
            calls+=1
            attempt=number+retry
            if args.edit_mode!='function':
                src=best.decode()
                error=''
                if broken and retry==0:
                    src,_,error=broken
                try:
                    if args.edit_mode in ('anchored','traced','interface'):
                        changed,plan=anchored_source(run,src,parent,memory,attempt,stalls+retry,error,
                                                   traced=args.edit_mode in ('traced','interface'),
                                                   check_interfaces=args.edit_mode=='interface')
                    else:
                        changed,plan=propose_source(run,src,parent,memory,attempt,error)
                    if args.edit_mode=='interface':
                        draft=changed
                        changed,audit=review_draft(run,src,draft,plan,attempt)
                        folder=run.root/'interface_reviews'/f'{number:03d}-{calls:04d}'
                        folder.mkdir(parents=True)
                        (folder/'coder_draft.c').write_bytes(draft)
                        (folder/'reviewed.c').write_bytes(changed)
                        run.save(folder.relative_to(run.root)/'review.json',audit)
                        plan['interface_review']=str(folder.relative_to(run.root))
                        run.save(folder.relative_to(run.root)/'plan.json',plan)
                    digest=hashlib.sha256(changed).digest()
                    if digest in seen:
                        raise ValueError('Duplicate source')
                    names=plan['functions']
                    break
                except ValueError as exc:
                    memory.append({'proposal_error':str(exc)})
                    continue
            f=witness_for(run,parent,stalls+retry,best.decode(),attempt)
            src=best.decode()
            if broken and retry==0:
                src,plan,error=broken
                f={'compiler_feedback':error,'intended_fix':plan['diagnosis'],'witness':f}
                plan={**plan,'diagnosis':'Correct the compiler errors in your previous attempted fix. '+plan['diagnosis']}
            else:
                try:
                    plan=diagnose(run,src,f,memory[-3:],attempt)
                except ValueError as e:
                    memory.append(str(e))
                    continue
            try:
                changed,names=propose(run,src,plan,f,attempt)
                digest=hashlib.sha256(changed).digest()
                if digest in seen:
                    raise ValueError('Duplicate source')
                break
            except ValueError as e:
                memory.append({'proposal_error':str(e),'plan':plan})
        else:
            print('Stopped: no novel candidate in eight attempts.',flush=True)
            break
        seen.add(digest)
        trial=evaluate(run,number,changed,replay=bool(pending))
        accepted=(trial['build'] and set(parent['hits']).issubset(trial['hits']) and
                  (trial['passed'],round(trial['progress'],3)) >= (parent['passed'],round(parent['progress'],3)))
        if accepted:
            review=generality_review(run,best.decode(),changed.decode(),number)
            trial['review']=review
            accepted=not review['fixture_shortcut']
        row={**trial,'accepted':accepted,'parent':parent['round'],'edited_functions':names,'plan':plan}
        run.save(f'rounds/{number:03d}/decision.json',row)
        history.append(row)
        memory.append({'score':trial['passed'],'retained':accepted,'plan':plan,'diagnostic':trial['diagnostic'][:500]})
        if args.edit_mode in ('traced','interface'):
            memory[-1]['loss_of_passing_cases']=sorted(set(parent['hits'])-set(trial['hits']))
            memory[-1]['change_in_transcript_score']=round(trial['progress']-parent['progress'],3)
            if trial.get('review'):
                memory[-1]['shortcut_review']=trial['review']
        broken=None if broken or trial['build'] else (changed.decode(),plan,trial['diagnostic'])
        if accepted:
            stalls=0 if trial['passed']>parent['passed'] or trial['progress']>parent['progress']+.03 else stalls+1
            best,parent=changed,trial
        else:
            stalls+=1
        print(f"Round {number}: {trial['passed']}/{len(run.tests)}, retained {parent['round']}; {','.join(names)}",flush=True)
    run.source_path('rideshare.c').write_bytes(best)
    for number in sorted({0,1,parent['round'],history[-1]['round']} & set(range(len(history)))):
        path=f'additional_round_{number:03d}.json'
        if not (run.root/path).exists():
            run.save(path,grade(run,run.root/'rounds'/f'{number:03d}'/'source'))
    run.save('autonomous_results.json',{'history':history,'retained_round':parent['round'],
             'repair_budget':manifest['max_repairs'] if args.close_pilot else args.rounds,
             'stop_reason':args.close_pilot or ('all tests passed' if not parent['failures'] else
                           'round limit' if history[-1]['round']==limit else 'proposal retries exhausted'),
             'seed_sha256':hashlib.sha256((seed/'rideshare.c').read_bytes()).hexdigest(),
             'protocol':'fixed_agent_only','proposal_attempts':calls})
    print('Final retained score:',parent['passed'],'/',len(run.tests),flush=True)

if __name__=='__main__':
    main()
