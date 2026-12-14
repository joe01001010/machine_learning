"""Additional CLI/file checks using expectations independent of the frozen transcript builder."""
import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from experiment import Config, Experiment


def setup(name, prices):
    return ['y', *map(str, prices), name]


def checks():
    prices = (3, .25, .75, 2)
    start = ['a', 'b', *setup('West', prices), 'n']
    shutdown = ['West', '-1', 'a', 'b']
    many = ['a','b', *setup('West', prices), *setup('East', (.1, 50, .1, 50)), 'n']
    def case(label, stream, args, stdout=(), files=None, forbidden=()):
        return dict(label=label, stdin='\n'.join(stream)+'\n', args=args, stdout=stdout,
                    files=files or {}, forbidden=forbidden)
    return [
        case('Two rejected logins', ['a','wrong','bad','b'], [], ['Invalid username or password', 'Exiting RideShare'], forbidden=['Setup rideshare information']),
        case('One-mile lower bound and exact fare', start+['West', '1','n']+shutdown,
             ['--test-minutes','1'], [r'1\s+1\.0\s+1\s+4\.00']),
        case('100-mile upper bound and duration override', start+['West','100','n']+shutdown,
             ['--test-minutes','149'], [r'1\s+100\.0\s+149\s+115\.25']),
        case('Normal duration and fare for one mile', start+['West','1','n']+shutdown,
             [], [r'1\s+1\.0\s+1\s+4\.00']),
        case('Invalid numeric sentinel prefix followed by a valid trip',
             start+['West','-1oops','1','n']+shutdown, ['--test-minutes','1'],
             [r'Error: Enter a number', r'1\s+1\.0\s+1\s+4\.00']),
        case('Rating averages exclude unrated rides',
             start+['West','2','Y','1','2','3','4','West','2','N','West','2','Y','5','4','3','2']+shutdown,
             ['--test-minutes','2'], [r'3\s+6\.0\s+6\s+15\.00',r'3\.00\s+3\.00\s+3\.00\s+3\.00'], forbidden=[r'(?i)\bnan\b']),
        case('Sorted summaries and distinct files with different fares',
             many+['East','1','n','West','1','n']+shutdown,['--test-minutes','1'],
             [r'East Summary Report[\s\S]*West Summary Report'],
             {'East.txt':[r'East Summary Report',r'1\s+1\.0\s+1\s+50\.20','No Ratings Currently'],
              'West.txt':[r'West Summary Report',r'1\s+1\.0\s+1\s+4\.00','No Ratings Currently']}),
    ]


def grade(exp, source):
    cases=checks()
    with tempfile.TemporaryDirectory() as tmp:
        build=Path(tmp)/'build'
        build.mkdir()
        shutil.copy2(source/'rideshare.c',build)
        compiled=exp.build(build)
        evidence=[]
        for test in cases:
            with tempfile.TemporaryDirectory() as temp:
                work=Path(temp)
                if not compiled['success']:
                    evidence.append({**test,'passed':False,'build':compiled})
                    continue
                binary=work/'program'
                shutil.copy2(build/'program',binary)
                result=exp.process([str(binary),*test['args']],work,test['stdin'])
                stdout=result['stdout']
                files={}
                for name in test['files']:
                    path=work/name
                    if path.is_file() and not path.is_symlink():
                        files[name]=path.read_text(errors='replace')[:16000]
                passed=(result['return_code']==0 and not result['output_truncated']
                        and all(re.search(p,stdout) for p in test['stdout'])
                        and not any(re.search(p,stdout) for p in test['forbidden'])
                        and all(k in files and all(re.search(p,files[k]) for p in patterns)
                                for k,patterns in test['files'].items()))
                evidence.append({**test,'observed_stdout':stdout[:16000],'observed_files':files,
                                 'exit_code':result['return_code'],'passed':passed})
    return {'passed':sum(r['passed'] for r in evidence),'total':len(cases),'cases':evidence}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir',type=Path)
    p.add_argument('--project',type=Path)
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        runner=Experiment(Config(prompt='Check rideshare CLI',output=Path(temp),language='c',entrypoint='rideshare.c',timeout=2))
        sources={f'round_{d.name}':d/'source' for d in sorted((args.run_dir/'rounds').iterdir())}
        if args.project:
            sources['project']=args.project
        grades={name:grade(runner,src) for name,src in sources.items()}
        (args.run_dir/'independent_sessions.json').write_text(json.dumps(grades,indent=2))
        for name, row in grades.items():
            print(name,row['passed'], '/',row['total'], [c['label'] for c in row['cases'] if not c['passed']])
