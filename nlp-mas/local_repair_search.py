"""Local C repair with function-scoped proposals, executable evidence and checkpoint selection."""
import argparse
from collections import Counter
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import urllib.request

from run_rideshare_v1 import RideExperiment
from grade_rideshare_v1 import grade

# Mask comments and literals while locating the balanced braces of function bodies.
TOKENS = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
FUNCTION = re.compile(r'(?m)^(?:static\s+)?(?:void|int|bool|double|long|float|char)\s+\**(\w+)\s*\([^;{}]*\)\s*\{')

def functions(source):
    masked = TOKENS.sub(lambda m: ' ' * len(m.group()), source)
    found = {}
    for m in FUNCTION.finditer(masked):
        depth = 1
        i = m.end()
        while i < len(masked) and depth:
            depth += (masked[i] == '{') - (masked[i] == '}')
            i += 1
        if not depth:
            found[m[1]] = (m.start(), i)
    return found

def compact(source):
    s = TOKENS.sub(lambda m: '' if m.group().startswith(('/',)) else m.group(), source)
    return '\n'.join(line for line in s.splitlines() if line.strip())

def mismatch(expected, observed):
    offset = len(os.path.commonprefix([expected, observed]))
    start=expected.rfind('\n',0,offset)+1
    return {'matching_characters':offset,'expected_line':expected[start:].partition('\n')[0],
            'observed_line':observed[start:].partition('\n')[0],'context':expected[max(0,offset-140):offset],
            'expected_next':expected[offset:offset+230],'actual_next':observed[offset:offset+230]}

def evaluate(run, number, source, replay=False):
    directory = run.root/'rounds'/f'{number:03d}'/'source'
    if replay:
        build=json.loads((directory.parent/'build.json').read_text())
        saved=json.loads((directory.parent/'executions.json').read_text())
    else:
        directory.mkdir(parents=True)
        (directory/'rideshare.c').write_bytes(source)
        build = run.build(directory)
    hits, failures, progress = [], [], []
    results = []
    for test in run.tests if build['success'] else []:
        record = saved[len(results)] if replay else run.execute(test,directory,run.hashes(directory))
        results.append(record)
        tid = test['test_case_id']
        if record['host_match']:
            hits.append(tid)
        expected = max(test['allowed_stdout'],key=lambda s:(len(os.path.commonprefix([s,record['stdout']])),
                     difflib.SequenceMatcher(None,s.splitlines(),record['stdout'][:len(s)+1500].splitlines()).ratio()))
        difference = mismatch(expected,record['stdout'])
        similarity = difflib.SequenceMatcher(None,expected.splitlines(),record['stdout'][:len(expected)+1500].splitlines(),autojunk=False).ratio()
        progress.append(similarity + difference['matching_characters']/max(1,len(expected)))
        if not record['host_match']:
            f = {'case':tid,'scenario':test['scenario'],'args':test['args'],'stdin':test['stdin'],
                 'output':difference,'exit':record['return_code'],'stderr':record['stderr'][:220]}
            if test['expected_files']:
                f['files']={name:mismatch(body,record['observed_files'].get(name,'')) for name,body in test['expected_files'].items()}
            failures.append(f)
    if not replay:
        run.save(f'rounds/{number:03d}/build.json',build)
        run.save(f'rounds/{number:03d}/executions.json',results)
    return {'round':number,'build':build['success'],'passed':len(hits),'hits':hits,'progress':sum(progress),
            'failures':failures,'diagnostic':build['stderr'][:1800] if not build['success'] else ''}

def chat(run, system, prompt, attempt, limit=1800, schema=None, reasoning=None):
    body={'model':run.config.shared_model,'messages':[{'role':'system','content':system},
          {'role':'user','content':prompt}], 'temperature':0.15 if attempt>1 else 0,
          'seed':attempt, 'max_tokens':limit}
    if getattr(run,'reasoning_model',False):
        body['chat_template_kwargs']={'enable_thinking':(not schema and limit>2000) if reasoning is None else reasoning}
        if body['chat_template_kwargs']['enable_thinking']:
            body['thinking_token_budget']=512
            body['max_tokens']=limit+512
    if schema:
        body['response_format']={'type':'json_schema','json_schema':{'name':'focus','schema':schema}}
    req=urllib.request.Request(run.config.endpoints[0],data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as resp:
        result=json.load(resp)
    run.trace({'role':'coder','request':body,'response':result})
    content=result['choices'][0]['message'].get('content')
    if not content:
        raise ValueError('Model returned no final response')
    return content

def focused_edit(run, source, witness, memory, attempt):
    spans=functions(source)
    import ast
    detail=witness['output']
    vicinity=detail['context'].splitlines()[-2:]+[detail.get('expected_line',''),detail.get('observed_line','')]+detail['actual_next'].splitlines()[:2]
    ranks={}
    for name,(a,b) in spans.items():
        emitted=set()
        for literal in re.findall(r'"(?:\\.|[^"\\])*"',compact(source[a:b])):
            try:
                emitted.update(ast.literal_eval(literal).splitlines())
            except (ValueError, SyntaxError):
                pass
        ranks[name]=sum(min(45,len(line)) for line in vicinity if line and line in emitted)
    nearby=max(ranks,key=ranks.get)
    expected=detail['expected_next'].splitlines()
    actual=detail['actual_next'].splitlines()
    spec=next(t for t in run.tests if t['test_case_id']==witness['case'])
    header=compact(source[:min(s for s,e in spans.values())])
    structs='\n'.join(re.findall(r'typedef struct[^}]+}\s*\w+;',header,re.S))
    fact={k:detail.get(k) for k in ('context','expected_line','observed_line')}
    fact.update(expected_following=expected[:3],actual_following=actual[:3],process_args=witness['args'])
    if expected and actual and expected[0]=='' and actual[0] in expected[1:3]:
        fact['edit_goal']='One empty output line is MISSING after '+repr(detail['context'].splitlines()[-1])+' and BEFORE '+repr(actual[0])+'. Insert one newline at this location; keep all subsequent output unchanged.'
    elif expected and actual and actual[0]=='' and expected[0] in actual[1:3]:
        fact['edit_goal']='One empty output line is EXTRA immediately before '+repr(expected[0])+'. Remove that newline only.'
    elif expected and actual and actual[0] in expected[1:3]:
        fact['edit_goal']='A whole output line with runtime data is missing BEFORE '+repr(actual[0])+'. Use the current object or state to print the value on its own line.'
    if all(re.fullmatch(r'[\d.\s+-]+',detail.get(k,'') or 'x') for k in ('observed_line','expected_line')) and witness['args']:
        fact['main_signature']=source[spans['main'][0]:source.find('{',spans['main'][0])].strip()
    if not expected and not actual and 'files' in witness:
        fact['file_evidence']=witness['files']
    anchors=bool(expected and actual and (actual[0] in expected[1:3] or expected[0] in actual[1:3]))
    if ranks[nearby] and (anchors or len(detail.get('expected_line',''))>2 and detail['expected_line'] in compact(source[spans[nearby][0]:spans[nearby][1]])):
        chosen=[nearby]
    else:
        menu=list(spans)
        question=('Name the function where the FIRST mismatching value is computed or printed. '
                  'If an argument is ignored, name the function that consumes that value. Select ONE name.\n'
                  +'Available functions: '+', '.join(menu)+'\nSource functions printing nearby text: '+str(sorted(ranks,key=ranks.get,reverse=True)[:3])
                  +'\nFailure: '+json.dumps(fact))
        choice=chat(run,'Local fault localization agent. Choose a function name, no explanation.',
                    question,attempt,60,{'type':'string','enum':menu})
        chosen=[json.loads(choice)]
    has_option_gap=('main_signature' in fact and 'argv' not in fact['main_signature'])
    if has_option_gap and not anchors:
        # Find the option consumer by tokens shared with its identifier. Feed
        # actual flag/value pairs from several frozen cases instead of one example.
        tokens=re.findall(r'[a-z]+',' '.join(witness['args']).lower())
        matches=[name for name in spans if any(len(t)>3 and t in name.lower() for t in tokens)]
        if matches:
            chosen=['main',matches[0]]
            options=sorted({tuple(t['args']) for t in run.tests})
            fact['option_evidence']={'provided_argument_vectors':options,
                'diagnosis':'The entrypoint does not read the supplied arguments. Implement option parsing and pass its actual runtime value to the consumer. Keep the ordinary path for zero arguments.'}
    excerpt='\n'.join(compact(source[s:e]) for name,(s,e) in spans.items() if name in chosen)
    needs_files=('files' in fact or 'file_evidence' in fact or any('file' in name.lower() for name in chosen))
    if needs_files:
        fact['expected_files']=spec['expected_files']
    instructions=('You are a C developer modifying only the functions supplied. Output complete changed C definitions. '
                  'Do not output the existing typedefs or prototypes. Keep any other output already correct byte-for-byte. '
                  'Use runtime fields and arguments, never hardcode example data. '
                  'When output contains an extra or missing blank line, change only the newline. '
                  'Use ordinary ASCII C source with real tabs/newlines escaped inside string literals.')
    if 'main' in chosen and witness['args']:
        instructions+=(' Support CLI options by reading argc/argv in main and propagate the chosen value '
                       'to the consumer at runtime. New shared declarations may precede main. Preserve normal behavior.')
    contract=next(r['text'] for r in run.requirements if r['requirement_id']==spec['requirement_id'])
    if has_option_gap:
        contract+='\n'+'\n'.join(r['text'] for r in run.requirements if any(a.startswith('--') and a in r['text'] for a in witness['args']))
    if not anchors and not ranks[nearby]:
        fact['expected_final_output']=spec['expected_stdout'][-950:]
    if not needs_files:
        fact['stdin']=spec['stdin']
    contract=run.config.prompt
    reply=chat(run,instructions,'Existing data types for reference:\n'+structs+'\nRelevant requirement: '+contract+
               '\nActual grading evidence: '+json.dumps(fact)+'\nRecent unsuccessful attempts: '+json.dumps(memory[-2:])[:1000]+
               '\nEdit the following source. Return the fixed function(s) only:\n'+excerpt+
               '\nRequested correction: '+fact.get('edit_goal',str(fact.get('option_evidence','resolve the observed discrepancy'))),attempt,2400)
    code=reply.strip().removeprefix('```c').removeprefix('```').removesuffix('```').strip()
    generated=functions(code)
    edits=[]
    for name in chosen:
        if name not in generated:
            continue
        a,b=generated[name]
        edits.append((*spans[name],code[a:b]))
    if not edits:
        raise ValueError('No complete selected function returned.')
    # Additional declarations are accepted only ahead of the first selected function.
    prefix=code[:min(generated[name][0] for name in chosen if name in generated)].strip()
    if prefix and not any(token in prefix for token in ('typedef struct', '```')):
        first=min(a for a,b in spans.values())
        edits.append((first,first,prefix+'\n'))
    for a,b,replacement in sorted(edits,reverse=True):
        source=source[:a]+replacement+source[b:]
    return source.encode(),chosen

def generality_review(run, parent, candidate, attempt):
    diff='\n'.join(difflib.unified_diff(compact(parent).splitlines(),compact(candidate).splitlines(),n=2))
    added='\n'.join(line[1:] for line in diff.splitlines() if line.startswith('+') and not line.startswith('+++'))
    removed='\n'.join(line[1:] for line in diff.splitlines() if line.startswith('-') and not line.startswith('---'))
    pattern=r'"(?:\\.|[^"\\])*"|\b\d+(?:\.\d+)?\b'
    literals=sorted((Counter(re.findall(pattern,added))-Counter(re.findall(pattern,removed))).keys())
    if not literals:
        return {'fixture_shortcut':False,'reason':'No fixture literal introduced by the edit.'}
    reply=chat(run,'Audit the added code for a literal that substitutes a specific test answer for runtime computation. '
               'Choose the exact offending literal, or NONE. Normal domain bounds, format strings, initialization and comparisons are valid.',
               run.config.prompt+'\nChange:\n'+diff,attempt,160,{'type':'string','enum':['NONE',*literals]})
    literal=json.loads(reply)
    if literal!='NONE':
        instruction=('Independently assess a code review objection. Require evidence that a '
            'specific test answer has been hard-coded in place of computing a value. Verify the proposed '
            'counterexample against the changed code and the requirements. Normal initialization, empty '
            'state, field formatting, validation bounds and command parsing are legitimate. Reject the '
            'candidate only if it demonstrably special-cases test data. Otherwise accept.')
        prompt=run.config.prompt+'\nPatch:\n'+diff+'\nFlagged literal: '+literal
        schema={'type':'object','required':['explanation','shortcut'],'additionalProperties':False,
                'properties':{'explanation':{'type':'string','maxLength':350},'shortcut':{'type':'boolean'}}}
        for budget in (240,720):
            try:
                verdict=json.loads(chat(run,instruction,prompt,attempt,budget,schema))
                break
            except ValueError:
                if budget==720:
                    return {'fixture_shortcut':True,'reason':'No complete local review verdict','literal':literal}
        return {'fixture_shortcut':verdict['shortcut'],'reason':verdict['explanation'],'literal':literal}
    return {'fixture_shortcut':literal!='NONE','reason':literal}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path,help='Original frozen run with round 000 source')
    p.add_argument('--rounds',type=int,default=30)
    p.add_argument('--resume',type=Path)
    p.add_argument('--restore-round',type=int,help='Resume from this archived checkpoint while counting all preceding trials.')
    args=p.parse_args()
    ref=args.baseline.resolve()
    seed=ref/'rounds/000/source'
    run=RideExperiment(ref,None,ref/'test_plan.json',seed,args.rounds)
    if args.resume:
        # The disposable constructor output has no trial data. Resume in the supplied archive.
        run.root=args.resume.resolve()
        run.app=run.root/'app'
        run.requirements=json.loads((run.root/'requirements.json').read_text())
        run.tests=json.loads((run.root/'test_plan.json').read_text())['tests']
    else:
        run.intake()
        run.design_tests()
    print(run.root,flush=True)
    best=(seed/'rideshare.c').read_bytes()
    current=evaluate(run,0,best,replay=bool(args.resume))
    history=[{**current,'accepted':True,'parent':None}]
    memory=[]
    if args.resume:
        for file in sorted((run.root/'rounds').glob('*/decision.json')):
            row=json.loads(file.read_text())
            history.append(row)
            if row['accepted'] and (args.restore_round is None or row['round']<=args.restore_round):
                current=row
                best=(file.parent/'source/rideshare.c').read_bytes()
            memory.append({'grade':row['passed'],'accepted':row['accepted'],'diagnostic':row['diagnostic'][:900]})
    proposals=0
    attempted={hashlib.sha256(p.read_bytes()).digest() for p in (run.root/'rounds').glob('*/source/rideshare.c')}
    print(f'Seed: {current["passed"]}/{len(run.tests)}',flush=True)
    for n in range(len(history),args.rounds+1):
        if not current['failures']:
            break
        cases=current['failures']
        # Rotate witnesses after stalled attempts so one long scenario cannot starve the rest.
        stalled=sum(1 for h in history[current['round']+1:] if not h['accepted'])
        focus=cases[stalled%len(cases)]
        src=best.decode()
        pending=run.root/'rounds'/f'{n:03d}'
        for retry in range(4):
            if (pending/'executions.json').exists():
                changed=(pending/'source/rideshare.c').read_bytes()
                chosen=['recovered submission']
                break
            proposals+=1
            try:
                focus=cases[(stalled+retry)%len(cases)]
                changed,chosen=focused_edit(run,src,focus,memory,n+retry)
                if hashlib.sha256(changed).digest() in attempted:
                    raise ValueError('Identical source has already been graded. Choose a different correction.')
                break
            except ValueError as exc:
                memory.append({'proposal_error':str(exc)})
        else:
            print('Stopped after four unusable proposals.',flush=True)
            break
        trial=evaluate(run,n,changed,replay=(pending/'executions.json').exists())
        attempted.add(hashlib.sha256(changed).digest())
        accepted=(trial['build'] and set(current['hits']).issubset(trial['hits'])
                  and (trial['passed'],round(trial['progress'],4)) >= (current['passed'],round(current['progress'],4)))
        if accepted:
            review=generality_review(run,src,changed.decode(),n)
            trial['generality_review']=review
            accepted=not review['fixture_shortcut']
        history.append({**trial,'parent':current['round'],'accepted':accepted})
        memory.append({'functions':chosen,'accepted':accepted,
                       'grade':trial['passed'],'diagnostic':trial.get('generality_review',{}).get('reason',trial['diagnostic']),
                       'next_difference':trial['failures'][0]['output'] if trial['failures'] else None})
        if accepted:
            current,best=trial,changed
        run.save(f'rounds/{n:03d}/decision.json',history[-1])
        print(f"Round {n}: {trial['passed']}/{len(run.tests)}; build={trial['build']}; retained={current['round']}",flush=True)
    run.source_path('rideshare.c').write_bytes(best)
    (run.root/'autonomous_results.json').write_text(json.dumps({'retained_round':current['round'],'repair_budget':args.rounds,
             'proposal_calls':proposals,'history':history,'seed_sha256':hashlib.sha256((seed/'rideshare.c').read_bytes()).hexdigest()},indent=2))
    for number in {0,1,current['round'],history[-1]['round']} & set(range(len(history))):
        (run.root/f'additional_round_{number:03d}.json').write_text(json.dumps(grade(run,run.root/'rounds'/f'{number:03d}'/'source'),indent=2))
    print('Verified retained round',current['round'],current['passed'],'/',len(run.tests),flush=True)

if __name__=='__main__':
    main()
