"""Let the local coder choose edits anywhere in the source using frozen execution evidence."""
import json
import difflib
import re
from collections import Counter

from local_repair_search import TOKENS, chat, compact, functions
from runtime_feedback import trace_witness


def visible_lines(source):
    masked = TOKENS.sub(lambda m: '\n' * m.group().count('\n') if m.group().startswith('/')
                        else m.group(), source)
    return [(index, line.strip()) for index,line in enumerate(masked.splitlines()) if line.strip()]


def locate_quote(source, start, end, old):
    lines=source[start:end].splitlines(keepends=True)
    visible=visible_lines(source[start:end])
    needles=[line for i,line in visible_lines(old)]
    labels=[line for i,line in visible]
    hits=[i for i in range(len(labels)-len(needles)+1) if needles and labels[i:i+len(needles)]==needles]
    if len(hits)!=1:
        return None
    first=visible[hits[0]][0]
    last=visible[hits[0]+len(needles)-1][0]
    return start+sum(map(len,lines[:first])),start+sum(map(len,lines[:last+1]))


def closest_failure(run, parent, offset):
    directory=run.root/'rounds'/f"{parent['round']:03d}"
    records=json.loads((directory/'executions.json').read_text())
    candidates=[]
    for test,record in zip(run.tests,records,strict=True):
        if record['host_match']:
            continue
        actual=record['stdout'].splitlines(keepends=True)
        if len(actual)>2000:
            actual=actual[:2000]
        def compare(output):
            return difflib.SequenceMatcher(None,output.splitlines(keepends=True),actual,autojunk=False)
        match=max((compare(s) for s in test['allowed_stdout']),key=lambda obj:obj.ratio())
        def edits(diff):
            return [{'after':diff.a[max(0,i-1):i],'expected':diff.a[i:j][:4],
                     'actual':diff.b[k:l][:4],'before':diff.a[j:j+1]}
                    for tag,i,j,k,l in diff.get_opcodes() if tag!='equal']
        output=edits(match)
        files={}
        for name,wanted in test['expected_files'].items():
            observed=record['observed_files'].get(name)
            if observed!=wanted:
                files[name]={'status':'missing' if observed is None else 'differs',
                             'changes':edits(difflib.SequenceMatcher(None,wanted.splitlines(True),
                                             (observed or '').splitlines(True),autojunk=False))[:3]}
        cost=len(output)+len(files)
        target={'case':test['test_case_id'],'stdin':test['stdin'][:450],'arguments':test['args'],
                'differences':output[:5],'file_differences':files,'exit':record['return_code']}
        candidates.append((cost,-match.ratio(),target))
    candidates.sort(key=lambda item:item[:2])
    def first_difference(item):
        target=item[2]
        difference=target['differences'][:1] or target['file_differences']
        if isinstance(difference,list):
            difference=[(d['expected'],d['actual']) for d in difference]
        return json.dumps(difference,sort_keys=True)
    frequency=Counter(first_difference(item) for item in candidates)
    candidates.sort(key=lambda item:-frequency[first_difference(item)])
    target=candidates[offset%len(candidates)][2]
    target['sessions_with_same_first_difference']=frequency[first_difference((0,0,target))]
    return target


def parse_quoted_edits(answer):
    marker=re.compile(r'^[ \t]*(?:SECTION|Section):?[ \t]+`?([\w]+)`?[ \t]*\r?\n'
                      r'[ \t]*<<<<<<< SEARCH[ \t]*\r?\n(.*?)^[ \t]*=======[ \t]*\r?\n'
                      r'(.*?)^[ \t]*>>>>>>> REPLACE[ \t]*$',re.M|re.S)
    edits=[{'section':m[1],'old':m[2],'new':m[3]} for m in marker.finditer(answer)]
    if not 1 <= len(edits) <= 6 or answer.count('<<<<<<< SEARCH')!=len(edits):
        raise ValueError('Return one to six complete SECTION, SEARCH and REPLACE blocks.')
    return {'cause':answer[:marker.search(answer).start()].strip()[:350],'edits':edits}


def anchored_source(run, source, parent, previous, attempt, offset, compiler_error, traced=False,
                    check_interfaces=False, supplied_feedback=None):
    if supplied_feedback is None:
        target=trace_witness(run,parent,offset) if traced else closest_failure(run,parent,offset)
    else:
        target=supplied_feedback
    if supplied_feedback is None and getattr(run,'continuation',False):
        test=next(t for t in run.tests if t['test_case_id']==target['case'])
        saved=json.loads((run.root/'rounds'/f"{parent['round']:03d}"/'executions.json').read_text())
        actual=next(e for e in saved if e['test_case_id']==target['case'])
        expected=max(test['allowed_stdout'],key=lambda s: difflib.SequenceMatcher(
            None,s.splitlines(),actual['stdout'].splitlines(),autojunk=False).ratio())
        def comparison(want,got):
            return list(difflib.unified_diff(got.splitlines(keepends=True),want.splitlines(keepends=True),
                        fromfile='observed',tofile='required',n=3))[:40]
        target['stdout_diff']=comparison(expected,actual['stdout'])
        target['file_diffs']={name:comparison(content,actual['observed_files'].get(name,''))
                              for name,content in test['expected_files'].items()}
        target['requirement']=next(r['text'] for r in run.requirements if r['requirement_id']==test['requirement_id'])
    sections=functions(source)
    task=('You are maintaining an existing application. Select ONE actual behavioral defect demonstrated by '
          'the test agent. Examine the transcript differences, including empty lines and file contents. '
          'Implement a minimal change that resolves the defect for all valid inputs. Keep all existing '
          'correct behavior. Each edit must quote complete consecutive existing C lines in old, exactly '
          'as they appear in the selected function, then supply the replacement lines in new. Prefer one '
          'or two distinctive anchor lines. To insert, '
          'quote one existing line and include it with the insertion. To remove lines set new to an empty '
          'string. Use the declarations section for file-level changes. Fix compilation errors first. '
          'Start with a one-sentence diagnosis, then send one or more blocks in this exact format. '
          'Write literal C, preserving quotes and backslashes exactly as in C.\n'
          'SECTION function_name\n<<<<<<< SEARCH\nexisting lines\n=======\nreplacement lines\n>>>>>>> REPLACE')
    if traced:
        task+=('\nUse the dynamic call trace to locate the first observable discrepancy. When one '
               'line is missing or extra, preserve the surrounding output exactly. If a printed '
               'value is wrong, follow the inputs back to their calculation. Changes must work for '
               'different runtime inputs. After a rejected attempt use the recorded feedback.')
    if check_interfaces:
        task+=('\nBefore submitting, inspect the declaration, implementation signature and every caller '
               'of any affected function together. Coordinate all necessary replacements in one draft. '
               'Use SECTION declarations for prototypes above the first definition. Preserve a current '
               'interface whenever the behavioral fix can be made entirely inside the function.')
    if getattr(run,'continuation',False):
        task+=('\nRead the observed-to-required diff literally, including whitespace. Localize the '
               'earliest incorrect output or state transition. Make the smallest general patch that '
               'eliminates it while preserving the parts that already match. When a previous patch '
               'regressed, reconsider its diagnosis.')
    prompt=('Requirements\n'+run.config.prompt+'\nSource\n'+compact(source)+'\nTest agent feedback\n'+
            json.dumps(target)+'\nPrior outcomes\n'+json.dumps(previous[-3:])[-1100:]+
            '\nCompiler feedback\n'+compiler_error)
    result=parse_quoted_edits(chat(run,task,prompt,attempt,1600,reasoning=True))
    sections['declarations']=(0,min(a for a,b in sections.values()))
    patches=[]
    for edit in result['edits']:
        if edit['section'] not in sections:
            raise ValueError('Unknown source section '+edit['section'])
        start,end=sections[edit['section']]
        match=locate_quote(source,start,end,edit['old'])
        if match is None:
            raise ValueError('Quote unique existing lines in '+edit['section']+' for '+repr(edit['old'][:120]))
        position,end=match
        removed=source[position:end]
        replacement=edit['new'].strip('\n')
        if replacement and removed.endswith('\n'):
            replacement+='\n'
        patches.append((position,position+len(removed),replacement))
    boundary=len(source)
    for start,end,new in sorted(patches,reverse=True):
        if end>boundary:
            raise ValueError('Quoted edits overlap')
        source=source[:start]+new+source[end:]
        boundary=start
    return source.encode(),{'diagnosis':result['cause'],'functions':[e['section'] for e in result['edits']],
                            'feedback_cases':[target['case']]}


def failure_evidence(run, parent, offset):
    tests = {test['test_case_id']: test for test in run.tests}
    failures = parent['failures'][offset:] + parent['failures'][:offset]
    evidence = []
    signatures = set()
    for failure in failures:
        test = tests[failure['case']]
        difference = failure['output']
        files = {name: [detail['expected_line'], detail['observed_line']]
                 for name, detail in failure.get('files', {}).items()
                 if detail['expected_next'] or detail['actual_next']}
        signature = (difference['expected_line'], difference['observed_line'], tuple(files))
        if signature in signatures:
            continue
        signatures.add(signature)
        evidence.append({'case': failure['case'], 'scenario': failure['scenario'],
                         'args': failure['args'], 'stdin': failure['stdin'][:300],
                         'matching_prefix_ends_with': difference['context'][-75:],
                         'expected_continuation': difference['expected_next'][:170],
                         'actual_continuation': difference['actual_next'][:170],
                         'file_mismatches_expected_actual': files})
        if len(evidence) == 5:
            break
    return evidence


def propose_source(run, source, parent, previous, attempt, compiler_error=''):
    # Preserve source line numbers when suppressing comments in the prompt.
    visible = TOKENS.sub(lambda m: '\n' * m.group().count('\n') if m.group().startswith('/')
                         else m.group(), source)
    listing = '\n'.join(f'{i} {line.strip()}' for i, line in enumerate(visible.splitlines(), 1)
                        if line.strip())
    units = [r['text'] for r in run.requirements]
    failures = failure_evidence(run, parent, (attempt-1) % len(parent['failures']))
    task = ('Act as the developer receiving a kickback from the test agent. Read all requirements and '
            'the current source. Work out which underlying defects explain the observed failures. '
            'You may fix multiple related defects in one submission. Use the program input and runtime state. '
            'Keep existing correct protocol text and behavior. Repair the implementation, including '
            'cross-function interactions when necessary. Supply edits against the numbered source. '
            'Each edit REPLACES its entire inclusive line range. To insert code, include one existing '
            'line in the replacement. Provide literal C source without line numbers or Markdown.')
    prompt = ('Requirements\n'+'\n'.join(units)+'\nNumbered current source\n'+listing+
              '\nTest feedback\n'+json.dumps(failures)+'\nCompiler feedback\n'+compiler_error+
              '\nPrior attempts\n'+json.dumps(previous[-4:])[-1500:])
    lines = source.splitlines(keepends=True)
    location = {'type':'integer','minimum':1,'maximum':len(lines)}
    edit = {'type':'object','additionalProperties':False,'required':['start','end','replacement'],
            'properties':{'start':location,'end':location,'replacement':{'type':'string'}}}
    schema = {'type':'object','additionalProperties':False,'required':['diagnosis','edits'],
              'properties':{'diagnosis':{'type':'string','maxLength':350},
                            'edits':{'type':'array','minItems':1,'maxItems':15,'items':edit}}}
    answer = json.loads(chat(run, task, prompt, attempt, 1900, schema, reasoning=True))
    previous_start = len(lines)+1
    for edit in sorted(answer['edits'], key=lambda e: e['start'], reverse=True):
        start, end = edit['start'], edit['end']
        if not 1 <= start <= end < previous_start:
            raise ValueError('Overlapping or invalid line range')
        replacement = edit['replacement']
        lines[start-1:end] = [replacement.rstrip('\n')+'\n'] if replacement else []
        previous_start = start
    plan = {'diagnosis': answer['diagnosis'], 'functions': [],
            'ranges': [[e['start'], e['end']] for e in answer['edits']],
            'feedback_cases': [f['case'] for f in failures]}
    return ''.join(lines).encode(), plan
