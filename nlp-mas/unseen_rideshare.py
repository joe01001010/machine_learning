"""Freeze locally authored sessions before grading the identified rideshare copy once."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen

from experiment import Config, Experiment
from grade_rideshare_v1 import checks as previously_disclosed
from unseen_sessions import compile_case, evaluate_case, FAMILIES, PROPERTIES

BASE=Path(__file__).resolve().parent
def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def save(path,value):
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False)

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

CONTRACT="""The CLI reads one token per input line. Login takes user ID then password.
Set up each unique organization with y, four prices in order (base, per-minute, per-mile, minimum), then name. End setup with n.
Each ride takes organization name, miles, then y/n for survey, then four category scores if y.
Finish with an existing org name, -1, a, b. Files are <organization>.txt. Summaries with no rides say There were no rides.
Receipt columns are per-org ride ordinal, miles, minutes and fare. Summary columns are count, total miles, minutes and fares.
The report shows four category averages (or No Ratings Currently if ridden but unrated). Use alphabetic names, explicit complete sessions.
Design case JSON with keys title, intent, login (array of [id,password] pairs), minutes (integer 0..240 or null for normal timing),
orgs (each is [name,base,perMinute,perMile,minimum], all strings), rides (0..5 objects each with select, miles, survey strings and ratings string array),
shutdown (an existing name; empty string for lockout), checks (nonempty subset of receipts,file_totals,ratings,summary_order,selection_order,retries,lockout).
A price, select, miles, survey, or individual rating field can contain successive rejected tokens then the final valid one, separated by |.
Use distances with at most one decimal place, ordinary decimal prices, and organization names of 2..19 alphanumeric characters starting with a letter.
Use at most 4 orgs and 5 rides. Test bad numeric tokens only when unequivocally invalid under the contract. For login lockout use two bad pairs,
no orgs or rides, and only the lockout check. For any successful login, include two or more substantive applicable checks.
Use order checks only with multiple orgs. A retries check verifies documented diagnostic counts; only request it when bad input is present.
No files, prior cases, application source, outputs, or previous agent conversations are available. Generate data and selected properties yourself."""

def ask(root, role, model, port, task, prompt, seed, limit, schema=None):
    body={'model':model,'messages':[{'role':'system','content':task},{'role':'user','content':prompt}],
          'temperature':0.45 if role=='designer' else 0,'seed':seed,'max_tokens':limit,
          'response_format':{'type':'json_object'}}
    if role=='designer': body['chat_template_kwargs']={'enable_thinking':False}
    if schema:
        body['response_format']={'type':'json_schema','json_schema':{'name':role,'schema':schema}}
    req=Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=json.dumps(body).encode(),
                headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=220) as resp: response=json.load(resp)
    with (root/'test_agent_trace.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps({'time':now(),'role':role,'request':body,'response':response})+'\n')
    return json.loads(response['choices'][0]['message']['content'])


def obj(fields):
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}


def array(items,low,high):
    return {'type':'array','items':items,'minItems':low,'maxItems':high}


def author_schema(auth):
    string={'type':'string'}
    ride=obj(dict(select=string,miles=string,survey=string,ratings=array(string,0,4)))
    schema=obj(dict(title=string,intent=string,auth={'type':'string','enum':[auth]},
               wrong_id=string,wrong_password=string,minutes={'type':['integer','null']},
               orgs=array(array(string,5,5),0,4),rides=array(ride,0,5),shutdown=string,
               checks=array({'type':'string','enum':list(PROPERTIES)},1,len(PROPERTIES))))
    if auth=='lockout':
        p=schema['properties']
        for key in ['orgs','rides']: p[key]['maxItems']=0
        p['shutdown']={'type':'string','enum':['']}
        p['checks']=array({'type':'string','enum':['lockout']},1,1)
    return schema

def design(candidate, resume=None):
    candidate=candidate.resolve()
    root=candidate/'unseen'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root.mkdir(parents=True)
    print(root,flush=True)
    specs=(BASE/'rideshare_v1_requirements.txt').read_text()
    prior_cases=read(candidate/'test_plan.json')['tests']+previously_disclosed()
    seen={(tuple(s['args']),s['stdin']) for s in prior_cases}
    known_hashes=sorted(digest(json.dumps([a,s]).encode()) for a,s in seen)
    models={}
    for role,port in [('designer',8006),('reviewer',8000)]:
        with urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=15) as response:
            models[role]=json.load(response)['data'][0]
    policy={'started':now(),'candidate_hash_from_prior_replay':read(candidate/'retained_replay.json')['source_sha256'],
            'quota_per_family':3,'families':FAMILIES,'known_input_hashes':known_hashes,'models':models,
            'requirements':specs,'contract':CONTRACT,'scoring':'A session passes if its process and every selected property pass.'}
    save(root/'protocol.json',policy)
    for file in ('unseen_sessions.py','unseen_rideshare.py'):
        shutil.copyfile(BASE/file,root/file)
    cases=[]
    if resume:
        resume=resume.resolve()
        if resume.parent!=root.parent or (resume/'seal.json').exists() or (resume/'first_grade_start.json').exists():
            raise ValueError('Resume only an ungraded, incomplete design for the same candidate.')
        save(root/'design_provenance.json',{'previous_design':resume.name})
        for record in sorted(resume.glob('design_*.json')):
            if not record.stem[7:].isdigit(): continue
            case=read(record)
            assert case['id']==f'U{len(cases)+1:02d}' and case['family']==FAMILIES[len(cases)//3]
            args,stdin,*_=compile_case(case)
            assert (tuple(args),stdin) not in seen
            seen.add((tuple(args),stdin));cases.append(case);save(root/record.name,case)
    for group,family in enumerate(FAMILIES):
        for slot in range(3):
          if group*3+slot<len(cases): continue
          feedback=''
          for attempt in range(12):
            focus=('Use auth=lockout. Supply two incorrect credential values, empty orgs and rides, empty shutdown and only the lockout check.'
                   if group==slot==0 else
                   'Use auth=retry to exercise a rejected then successful login.' if group==0 and slot==1 else
                   'Use auth=success. Choose a distinct substantive behavior in this family.')
            if group==1:
                focus+=' Include at least one completed ride and the receipts check.'
                if slot==0: focus+=' Use null minutes to test the specified normal duration interval.'
            if group==2:
                focus+=' Set up at least two organizations in non-alphabetical order. Use a selection_order or summary_order check.'
            if group==3:
                focus+=' Exercise ratings in report files. At least one ride must submit a survey. Include the ratings check.'
            prompt=(specs+'\n'+CONTRACT+f'\nDesign ONE case in the family {family}. '+focus+
                    '\nThe form represents login with auth, wrong_id and wrong_password INSTEAD of a login list. The serializer supplies '
                    'the literal successful credentials a,b. It repeats the wrong pair twice for lockout. '
                    'For success, use empty strings for the unused wrong credentials. shutdown is ONLY the name of an existing org, '
                    'not shutdown credentials. For one org do not select ordering assertions. '
                    'For ratings, use ["1","2","3","4"] or another four input fields when answering yes; use [] when answering no. '
                    'Use naturally distinct fixture names. Cover a combination not already listed. Existing titles: '+
                    json.dumps([c['title'] for c in cases])+'\nReview feedback: '+feedback)
            try:
                require_auth='lockout' if group==slot==0 else 'retry' if group==0 and slot==1 else 'success'
                case=ask(root,'designer',models['designer']['id'],8006,'Design a single black-box test using the supplied input form.',
                           prompt,4127+group*64+slot*12+attempt,1500,author_schema(require_auth))
                auth=case.pop('auth')
                bad=[case.pop('wrong_id'),case.pop('wrong_password')]
                case['login']={'success':[['a','b']],'retry':[bad,['a','b']],'lockout':[bad,bad]}[auth]
                if auth!=require_auth: raise ValueError('Use the requested auth option '+require_auth)
                if auth!='lockout':
                    # Validate the session independently of property selection, then let
                    # the designer select checks compatible with its concrete inputs.
                    compile_case({**case,'checks':['file_totals']})
                    eligible=[]
                    for prop in PROPERTIES:
                        try:
                            compile_case({**case,'checks':[prop]})
                        except ValueError:
                            continue
                        eligible.append(prop)
                    if not set(case['checks'])<=set(eligible) or len(set(case['checks']))<2:
                        reselect=ask(root,'designer',models['designer']['id'],8006,'Select applicable assertions for your test case.',
                            'Review this case and choose at least two different assertions from the available list. '+focus+
                            '\nCase '+json.dumps(case)+'\nAvailable '+json.dumps(eligible),319+attempt,180,
                            obj({'checks':array({'type':'string','enum':eligible},2,len(eligible))}))
                        case['checks']=reselect['checks']
                args,stdin,_,_,_=compile_case(case)
                if group==1 and ('receipts' not in case['checks'] or slot==0 and case['minutes'] is not None):
                    raise ValueError('Include receipts and use normal duration in the first timing case.')
                if group==2 and (not {'selection_order','summary_order'}.intersection(case['checks']) or
                                 [o[0] for o in case['orgs']]==sorted(o[0] for o in case['orgs'])):
                    raise ValueError('Set up orgs out of order and select an ordering assertion.')
                if group==3 and ('ratings' not in case['checks'] or not any(r['ratings'] for r in case['rides'])):
                    raise ValueError('Include a rated ride and the ratings check.')
                if case['orgs'] and len(set(case['checks']))<2:
                    raise ValueError('Select at least two distinct applicable checks.')
                key=(tuple(args),stdin)
                if key in seen: raise ValueError('Duplicate input session. Pick different inputs.')
            except (ValueError,KeyError,TypeError,ArithmeticError) as err:
                feedback=str(err);continue
            review_prompt=(specs+'\n'+CONTRACT+'\nThis session passed static validation. Below is the actual expanded input, one token per line; '
                           'fractional numbers stay intact. Examine whether the selected assertions meaningfully exercise its central intent under the contract. '
                           'Approve reasonable cases. Reject only for a concrete substantive defect.\nDesign: '+
                           json.dumps(case)+'\nExact stdin:\n'+stdin)
            try:
                verdict=ask(root,'reviewer',models['reviewer']['id'],8000,'Independently review test designs using only the supplied contract.',
                            review_prompt,71,250,obj({'approve':{'type':'boolean'},'reason':{'type':'string','maxLength':210}}))
                if not verdict['approve']:
                    feedback=verdict['reason'];continue
            except (ValueError,KeyError,TypeError) as err:
                feedback=str(err);continue
            cases.append({**case,'family':family,'id':f'U{len(cases)+1:02d}'})
            seen.add(key)
            save(root/f'design_{len(cases):02d}.json',cases[-1])
            print(f'Approved {len(cases)} cases',flush=True)
            break
          else:
            raise RuntimeError(f'Could not complete {family} before grading: {feedback}')
    save(root/'frozen_suite.json',cases)
    save(root/'seal.json',{'frozen_at':now(),'sha256':{n:digest((root/n).read_bytes()) for n in
             ('protocol.json','frozen_suite.json','unseen_sessions.py','unseen_rideshare.py')}})
    print('Suite frozen',flush=True)

def grade(root):
    root=root.resolve()
    seal=read(root/'seal.json')
    assert all(digest((root/name).read_bytes())==h for name,h in seal['sha256'].items())
    assert all(digest((BASE/name).read_bytes())==seal['sha256'][name] for name in ('unseen_sessions.py','unseen_rideshare.py'))
    protocol=read(root/'protocol.json')
    source=(root.parent.parent/'app/rideshare.c').read_bytes()
    assert digest(source)==protocol['candidate_hash_from_prior_replay']
    cases=read(root/'frozen_suite.json')
    save(root/'first_grade_start.json',{'started':now(),'source_sha256':digest(source),'plan_hash':seal['sha256']['frozen_suite.json']})
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        exp=Experiment(Config(prompt='Blind first-pass holdout evaluation',output=Path(tmp),language='c',entrypoint='rideshare.c',timeout=3))
        (exp.app/'rideshare.c').write_bytes(source)
        build=exp.build(exp.app)
        save(root/'build.json',build)
        if not build['success']: raise RuntimeError('Candidate failed to build.')
        for c in cases:
            args,stdin,orgs,_,_=compile_case(c)
            with tempfile.TemporaryDirectory() as wd:
                wd=Path(wd)
                shutil.copy2(exp.app/'program',wd/'program')
                actual=exp.process([str(wd/'program'),*args],wd,stdin)
                files={p.name:p.read_text(errors='replace')[:16000] for name in orgs
                       for p in [wd/(name+'.txt')] if p.is_file() and not p.is_symlink()}
                checks=evaluate_case(c,actual,files)
                row={'id':c['id'],'title':c['title'],'family':c['family'],'passed':all(t['passed'] for t in checks),
                     'assertions':checks,'args':args,'stdin':stdin,'execution':actual,'files':files}
                save(root/(c['id']+'.json'),row);rows.append(row)
    save(root/'first_grade.json',{'finished':now(),'passed':sum(r['passed'] for r in rows),'total':len(rows),
         'assertions_passed':sum(t['passed'] for r in rows for t in r['assertions']),
         'assertions_total':sum(len(r['assertions']) for r in rows),'repair_feedback_events':0,'repair_rounds':0,
         'suite_sha256':seal['sha256']['frozen_suite.json'],'source_sha256':digest(source)})
    print(read(root/'first_grade.json'),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['design','grade']);parser.add_argument('directory',type=Path)
    parser.add_argument('--resume-design',type=Path)
    opts=parser.parse_args()
    if opts.stage=='design': design(opts.directory,opts.resume_design)
    else: grade(opts.directory)
