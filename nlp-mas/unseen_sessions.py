"""Declarative rideshare session inputs and semantic oracles, independent of prior suites."""
from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
import re

D = Decimal
PROPERTIES = ('receipts','file_totals','ratings','summary_order','selection_order','retries','lockout')
FAMILIES = ('Login and input validation', 'Duration and fares', 'Organization isolation and ordering',
            'Surveys and shutdown reports')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tokens(field):
    require(isinstance(field,str) and len(field)<=120 and '\n' not in field and '\r' not in field,
            'Fields must be short single-line strings.')
    return field.split('|')


def number(value, low, high, integer=False):
    pattern = r'[+-]?\d+' if integer else r'[+-]?(?:\d+\.?\d*|\.\d+)'
    if not re.fullmatch(pattern,value):
        return None
    n=D(value)
    return n if low<=n<=high else None


def compile_case(c):
    assertions=c['checks']
    require(isinstance(assertions,list) and assertions and set(assertions)<=set(PROPERTIES),'Unknown or empty checks.')
    require(isinstance(c['title'],str) and 3<=len(c['title'])<=140,'Supply a descriptive title.')
    require(isinstance(c['intent'],str) and 5<=len(c['intent'])<=400,'Supply an intent.')
    creds=c['login']
    require(isinstance(creds,list) and 1<=len(creds)<=2,'Login requires one or two credential pairs.')
    for pair in creds:
        require(isinstance(pair,list) and len(pair)==2 and all(len(tokens(x))==1 for x in pair),'Invalid credentials.')
    require(['a','b'] not in creds[:-1],'Login continued after a successful attempt.')
    stream=[s for pair in creds for s in pair]
    minutes=c['minutes']
    require(minutes is None or type(minutes) is int and 0<=minutes<=240,'Invalid duration override.')
    args=[] if minutes is None else ['--test-minutes',str(minutes)]
    errors=Counter()
    errors['login']=sum(pair!=['a','b'] for pair in creds)
    if creds[-1]!=['a','b']:
        require(len(creds)==2 and set(assertions)=={'lockout'} and not c['orgs'] and not c['rides'],
                'Lockout requires two failures and no subsequent setup or rides.')
        return args,'\n'.join(stream)+'\n',{},[],errors
    require('lockout' not in assertions,'Successful login is incompatible with lockout.')
    orgs={}
    def take(field,valid,key):
        seq=tokens(field)
        require(all(not valid(s) for s in seq[:-1]) and valid(seq[-1]),f'Invalid retry sequence: {field!r} ({key}).')
        errors[key]+=len(seq)-1
        stream.extend(seq)
        return seq[-1]
    require(1<=len(c['orgs'])<=4,'Use one to four organizations.')
    for org in c['orgs']:
        require(isinstance(org,list) and len(org)==5,'Organization needs name and four price strings.')
        name,*prices=org
        require(re.fullmatch(r'[A-Za-z][A-Za-z0-9]{1,18}',name) and name not in orgs,'Invalid or duplicate organization.')
        stream.append('y')
        orgs[name]=[D(take(p,lambda s:number(s,D('.1'),50) is not None,'number')) for p in prices]
        stream.append(name)
    stream.append('n')
    require(len(c['rides'])<=5,'Limit sessions to five completed rides.')
    rides=[]
    for ride in c['rides']:
        name=take(ride['select'],orgs.__contains__,'selection')
        require(all(not (re.fullmatch(r'[+-]?\d+(?:\.\d+)?',s) and D(s)==-1)
                    for s in tokens(ride['miles'])),'A complete -1 is reserved for shutdown.')
        miles=D(take(ride['miles'],lambda s:number(s,1,100) is not None,'number'))
        require(miles*10==(miles*10).to_integral_value(),'Distances must be representable at the published precision.')
        answer=take(ride['survey'],lambda s:s.lower() in ('y','n'),'survey')
        scores=ride['ratings']
        require(isinstance(scores,list) and len(scores)==(4 if answer.lower()=='y' else 0),'Wrong number of survey fields.')
        scores=[int(take(s,lambda v:number(v,1,5,True) is not None,'rating')) for s in scores]
        rides.append((name,miles,scores))
    require(c['shutdown'] in orgs,'Shutdown requires an existing organization name.')
    stream.extend([c['shutdown'],'-1','a','b'])
    require('receipts' not in assertions or rides,'Receipt assertion needs a ride.')
    require('retries' not in assertions or sum(errors.values())>0,'Retry assertion needs a retry.')
    if {'summary_order','selection_order'} & set(assertions):
        require(len(orgs)>1,'Ordering assertion needs multiple organizations.')
    return args,'\n'.join(stream)+'\n',orgs,rides,errors


ROW=re.compile(r'^\s*(\d+)[ \t]+(\d+\.\d)[ \t]+(\d+)[ \t]+(\d+\.\d{2})[ \t]*$',re.M)
AVG=re.compile(r'^\s*(\d+\.\d{2})[ \t]+(\d+\.\d{2})[ \t]+(\d+\.\d{2})[ \t]+(\d+\.\d{2})[ \t]*$',re.M)


def evaluate_case(case, execution, files):
    _,_,orgs,rides,errors=compile_case(case)
    stdout=execution['stdout']
    results=[]
    def test(label,ok,expected,actual):
        results.append(dict(assertion=label,passed=bool(ok),expected=str(expected)[:450],actual=str(actual)[:450]))
    test('Process completed',execution['return_code']==0 and not execution['output_truncated'],
         'exit 0, complete output',(execution['return_code'],execution['output_truncated']))
    checks=set(case['checks'])
    if 'lockout' in checks:
        test('Two login attempts then exit',stdout.count('Enter your Admin id.')==2 and 'Exiting RideShare' in stdout
             and 'Setup rideshare information' not in stdout,'two attempts, exit before setup',stdout)
        return results
    blocks=stdout.split('Current Ride Information')[1:]
    totals={name:[0,D(0),0,D(0)] for name in orgs}
    ratings={name:[] for name in orgs}
    if 'receipts' in checks or case['minutes'] is None and 'file_totals' in checks:
        test('Ride receipt count',len(blocks)==len(rides),len(rides),len(blocks))
    for index,(name,miles,scores) in enumerate(rides):
        block=blocks[index].split('Do you want to rate')[0] if index<len(blocks) else ''
        match=ROW.search(block)
        mins=case['minutes']
        if mins is None:
            mins=int(match[3]) if match else -1
            if 'receipts' in checks or 'file_totals' in checks:
                lo=int((D('1.2')*miles).to_integral_value(rounding=ROUND_FLOOR))
                hi=int((D('1.5')*miles).to_integral_value(rounding=ROUND_FLOOR))
                test(f'Ride {index+1} duration',lo<=mins<=hi,f'{lo}..{hi}',mins)
        base,per_minute,per_mile,minimum=orgs[name]
        fare=max(minimum,base+mins*per_minute+miles*per_mile)
        t=totals[name]
        t[0]+=1;t[1]+=miles;t[2]+=mins;t[3]+=fare
        if scores: ratings[name].append(scores)
        if 'receipts' in checks:
            ok=match and name in block.splitlines() and int(match[1])==t[0] and D(match[2])==miles and int(match[3])==mins and abs(D(match[4])-fare)<=D('.005')
            test(f'Ride {index+1} receipt',ok,(name,t[0],miles,mins,fare),(name in block.splitlines(),match.groups() if match else 'no numeric receipt'))
    for name,t in totals.items():
        body=files.get(name+'.txt','')
        if 'file_totals' in checks or 'ratings' in checks:
            test(name+' report identity',name+' Summary Report' in body,name+' Summary Report',body[:90])
        if 'file_totals' in checks:
            m=ROW.search(body)
            if t[0]:
                test(name+' totals',m and int(m[1])==t[0] and D(m[2])==t[1] and int(m[3])==t[2] and abs(D(m[4])-t[3])<=D('.005'),
                     t,m.groups() if m else body)
            else:
                test(name+' has no rides','There were no rides' in body,'There were no rides',body)
        if 'ratings' in checks:
            scores=ratings[name]
            if scores:
                expected=[D(sum(col))/len(scores) for col in zip(*scores)]
                m=AVG.search(body)
                test(name+' category averages',m and all(abs(D(v)-e)<=D('.005') for v,e in zip(m.groups(),expected)),
                     expected,m.groups() if m else body)
            else:
                text='No Ratings Currently' if t[0] else 'There were no rides'
                test(name+' empty ratings',text in body,text,body)
    if 'summary_order' in checks:
        headings=re.findall(r'^([A-Za-z0-9]+) Summary Report\s*$',stdout,re.M)
        test('Console summary order',headings==sorted(orgs),sorted(orgs),headings)
    if 'selection_order' in checks:
        first_menu=stdout.split('Enter the name of the ride share you want to use.')[0]
        names=re.findall(r'^RideShare Organization (.+?) ratings$',first_menu,re.M)
        test('Initial organization listing',names==sorted(orgs),sorted(orgs),names)
    if 'retries' in checks:
        labels={'login':'Invalid username or password','number':'Error: Enter a number','selection':"Error, the ride share you entered doesn't match.",
                'survey':'You did not enter a y or n.','rating':'Enter a number 1-5'}
        for key,count in errors.items():
            if count: test(key+' retry count',stdout.count(labels[key])==count,count,stdout.count(labels[key]))
    return results
