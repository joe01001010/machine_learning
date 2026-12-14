"""Collect execution evidence for one failed CLI case on an isolated Python snapshot."""
from collections import deque
from decimal import Decimal
from enum import Enum
from fractions import Fraction
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from uuid import uuid4


def _value(value, depth=0):
    """Bound values and avoid invoking application-defined repr methods."""
    typ = type(value)
    if typ in (str, int, float, bool, type(None), Fraction, Decimal):
        try:
            return repr(value)[:80]
        except (ValueError, OverflowError):
            return typ.__name__
    if isinstance(value, Enum):
        return typ.__name__ + '.' + value.name
    if depth < 2:
        if typ in (list, tuple):
            values = [_value(v, depth + 1) for v in value[:2]]
            if len(value) > 2:
                values.append('...')
            return '[' + ', '.join(values) + ']'
        fields = getattr(value, '__dict__', None)
        if isinstance(fields, dict):
            values = [f'{k}={_value(v, depth+1)}' for k,v in list(fields.items())[:2]
                      if not k.startswith('_') and not isinstance(v,type)]
            if values:
                return typ.__name__ + '(' + ', '.join(values) + ')'
    return typ.__name__


def _record(entry, output, args):
    work = Path.cwd()
    names = {str(path):str(path.relative_to(work)) for path in work.rglob('*.py')
             if path != Path(__file__).resolve()}
    recent = deque(maxlen=16)
    exceptions = deque(maxlen=12)
    visited = {}
    sequence = 0

    def trace(frame, event, arg):
        nonlocal sequence
        name = names.get(frame.f_code.co_filename)
        if name is None:
            return None
        if event not in ('line', 'return', 'exception'):
            return trace
        function = frame.f_code.co_name
        sequence += 1
        line = frame.f_lineno
        visited.setdefault((name, function), set()).add(line)
        local = {k:v for k,v in frame.f_locals.items()
                 if not k.startswith('_') and type(v).__name__ not in ('module', 'type', 'function')}
        # Recently assigned locals capture the state leading into this statement.
        detail = ', '.join(f'{k}={_value(v)}' for k,v in list(local.items())[-4:])[:190]
        if event == 'return':
            detail = 'return ' + _value(arg) + ('; ' + detail if detail else '')
        row = dict(sequence=sequence, file=name, function=function, line=line, event=event, detail=detail)
        if event == 'exception':
            kind, error, _ = arg
            if kind not in (SystemExit, StopIteration):
                row['detail'] = f'{kind.__name__}: {str(error)[:100]}; {detail}'
                exceptions.append(row)
        else:
            recent.append(row)
        return trace

    sys.argv = [str(entry), *args]
    sys.path[0] = str(entry.parent)
    sys.settrace(trace)
    try:
        runpy.run_path(str(entry), run_name='__main__')
    except SyntaxError as error:
        if error.filename in names and error.lineno:
            name=names[error.filename]
            exceptions.append(dict(sequence=sequence+1,file=name,function='<module>',line=error.lineno,
                                   event='compile_error',detail=error.msg))
        raise
    finally:
        sys.settrace(None)
        rows = sorted([*exceptions, *recent], key=lambda row:row['sequence'])
        output.write_text(json.dumps({'locations':rows, 'visited':[
            {'file':name, 'function':function, 'lines':sorted(lines)}
            for (name,function),lines in visited.items()]}), encoding='utf-8')


def collect_trace(exp, snapshot, case):
    """Replay case args/stdin, returning its original output and reached application locations."""
    snapshot = Path(snapshot)
    with tempfile.TemporaryDirectory(prefix='feature-trace-') as tmp:
        work = Path(tmp)/'app'
        shutil.copytree(snapshot,work)
        stem = '.trace_' + uuid4().hex
        worker = work/(stem+'.py')
        output = work/(stem+'.json')
        shutil.copyfile(__file__,worker)
        result = exp.process([sys.executable,'-B',str(worker),str(work/exp.entrypoint),
                              str(output),*case['args']],work,case.get('stdin',''))
        if result['execution_status'] != 'COMPLETED' or result['output_truncated'] or not output.is_file():
            raise ValueError(f"Trace unavailable: {result['execution_status']}, {result['stderr'][-400:]}")
        trace = json.loads(output.read_text(encoding='utf-8'))
    sources = {str(path.relative_to(snapshot)):path.read_text(encoding='utf-8').splitlines()
               for path in snapshot.rglob('*.py')}
    for row in trace['locations']:
        row['source'] = sources[row['file']][row['line']-1].strip()
    return {**trace, 'execution_status':result['execution_status'], 'return_code':result['return_code'],
            'stdout':result['stdout'], 'stderr':result['stderr'], 'isolation':result['isolation']}


if __name__ == '__main__':
    _record(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3:])
