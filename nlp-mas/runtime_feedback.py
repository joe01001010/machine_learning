"""Locate the C output calls around the first mismatch in an isolated Linux replay."""
from collections import Counter
from os.path import commonprefix
from pathlib import Path
import re
from tempfile import TemporaryDirectory


def trace_witness(run, parent, offset):
    cases={t['test_case_id']:t for t in run.tests}
    failures=parent['failures']
    def signature(f):
        return (f['output']['expected_line'],f['output']['observed_line'])
    frequency=Counter(map(signature,failures))
    ordered=sorted(failures,key=lambda f:-frequency[signature(f)])
    failure=ordered[offset%len(ordered)]
    test=cases[failure['case']]
    source=run.root/'rounds'/f"{parent['round']:03d}"/'source'/run.entrypoint
    evidence={'case':failure['case'],'requirement_id':test['requirement_id'],'args':test['args'],
              'session_input':test['stdin'],'first_mismatch':failure['output'],
              'files':failure.get('files',{}),'same_first_mismatch':frequency[signature(failure)]}
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        binary=work/'probe'
        build=run.process(['gcc','-std=c11','-O0','-g','-no-pie','-fno-builtin',str(source),
                           '-lm','-o',str(binary)],work,timeout=25)
        if build['return_code']:
            return evidence
        log=work/'calls'
        result=run.process(['ltrace','-i','-s','512','-o',str(log),'-e','printf+puts+putchar',
                            str(binary),*test['args']],work,test['stdin'],timeout=4)
        if result['execution_status']!='COMPLETED' or result['output_truncated'] or not log.is_file():
            return evidence
        stdout=result['stdout'].encode()
        allowed=[s.encode() for s in test['allowed_stdout']]
        expected=max(allowed,key=lambda s:len(commonprefix([s,stdout])))
        mismatch=len(commonprefix([expected,stdout]))
        if stdout==expected:
            return evidence
        pattern=r'^\[(0x[\da-f]+)\].*?->(printf|puts|putchar)\(.*?\)\s+=\s+(\d+)\s*$'
        position=0
        nearby=[]
        for address,call,count in re.findall(pattern,log.read_text(errors='replace'),re.M):
            size=1 if call=='putchar' else int(count)
            end=position+size
            if size and end>=mismatch-120 and position<=mismatch+120:
                nearby.append((hex(int(address,16)-1),position,end))
            position=end
        if position!=len(stdout) or not nearby:
            return evidence
        mapped=run.process(['addr2line','-e',str(binary),'-f',*[a for a,_,_ in nearby]],work)
        symbols=mapped['stdout'].splitlines()
        if len(symbols)!=2*len(nearby):
            return evidence
        lines=source.read_text().splitlines()
        emitters=[]
        for i,(_,start,end) in enumerate(nearby):
            line=re.search(r':(\d+)',symbols[2*i+1])
            if not line or not 1<=int(line[1])<=len(lines):
                continue
            emitters.append({'function':symbols[2*i],'source_line':lines[int(line[1])-1].strip(),
                'printed':stdout[start:end][:140].decode(errors='replace'),
                'position':'before' if end<=mismatch else 'after' if start>mismatch else 'first differing byte'})
        evidence['runtime_output_calls']=emitters
        evidence['expected_at_boundary']=expected[mismatch:mismatch+185].decode(errors='replace')
        evidence['actual_at_boundary']=stdout[mismatch:mismatch+185].decode(errors='replace')
    return evidence
