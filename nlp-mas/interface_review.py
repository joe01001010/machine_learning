"""Review direct function interfaces in a single C translation unit before submission."""
import difflib
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from local_repair_search import TOKENS, chat


def interface_sites(source):
    masked = TOKENS.sub(lambda m: re.sub(r'[^\n]', ' ', m[0]), source)
    masked = re.sub(r'(?m)^\s*#.*$',lambda m: re.sub(r'[^\n]', ' ', m[0]),masked)
    # Match balanced delimiters once, so nested calls and user-defined return types
    # can be indexed even when GCC rejects the argument types of a draft.
    stack=[]
    closes={}
    top_bodies=set()
    braces=0
    for m in re.finditer(r'[(){}]',masked):
        token=m[0]
        if token in '({':
            if token=='{':
                if not braces:
                    top_bodies.add(m.start())
                braces+=1
            stack.append((token,m.start()))
        elif stack and stack[-1][0]==('(' if token==')' else '{'):
            _,a=stack.pop()
            closes[a]=m.start()+1
            braces-=token=='}'
    occurrences=[]
    spans={}
    for m in re.finditer(r'\b([A-Za-z_]\w*)\s*\(',masked):
        end=closes.get(m.end()-1)
        if end is None:
            continue
        occurrences.append((m,end))
        body=end
        while body<len(masked) and masked[body].isspace():
            body+=1
        if body in top_bodies:
            spans[m[1]]=(m.start(),closes.get(body,len(masked)))
    groups = defaultdict(list)
    for match,end in occurrences:
        name = match[1]
        if name not in spans:
            continue
        start = match.start()
        owner = next((fn for fn,(a,b) in spans.items() if a <= start < b), None)
        if spans[name][0]==start:
            kind = 'definition'
        else:
            kind = 'call' if owner else 'declaration'
        line = source.count('\n', 0, start) + 1
        groups[name].append((kind, owner, line, line + source.count('\n', start, end),
                             ' '.join(source[start:end].split())))
    return groups


def compiler_check(source):
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'candidate.c'
        path.write_text(source, encoding='utf-8')
        proc = subprocess.run(['gcc', '-std=c11', '-Wall', '-fsyntax-only',
                               '-Werror=implicit-function-declaration', '-Werror=incompatible-pointer-types',
                               path.name], cwd=temp, capture_output=True, text=True, timeout=20)
        return {'ok':proc.returncode == 0, 'diagnostics':proc.stderr}


def apply_review(source, response, allowed):
    if response.strip() == 'KEEP':
        return source
    edits = list(re.finditer(r'^LINE (\d+)\s*\n(.*?)^END[ \t]*$',response,re.M|re.S))
    if not edits or len(edits) != len(re.findall(r'^LINE ',response,re.M)):
        raise ValueError('Incomplete interface review edit')
    lines = source.splitlines(keepends=True)
    seen = set()
    for edit in edits:
        line = int(edit[1])
        if line not in allowed or line in seen:
            raise ValueError('Repeated or unavailable line in review edit')
        seen.add(line)
        lines[line-1] = edit[2]
    return ''.join(lines)


def review_draft(run, before, draft, plan, attempt):
    source = draft.decode()
    old = interface_sites(before)
    current = interface_sites(source)
    check = compiler_check(source)
    touched = set(plan['functions'])
    for name, sites in current.items():
        def descriptions(rows):
            return [(kind, owner, text) for kind,owner,_,_,text in rows]
        if descriptions(sites) != descriptions(old.get(name, [])) or name in check['diagnostics']:
            touched.add(name)
    lines = source.splitlines()
    allowed = set()
    records = []
    for name in sorted(touched):
        for kind,owner,first,last,_ in current.get(name, []):
            records.append(f'{name} {kind}' + (f' in {owner}' if kind=='call' else ''))
            for n in range(first,last+1):
                records.append(f'{n}: {lines[n-1].strip()}')
                allowed.add(n)
    for n in re.findall(r'candidate\.c:(\d+):',check['diagnostics']):
        n=int(n)
        if 1<=n<=len(lines) and n not in allowed:
            records.append(f'{n}: {lines[n-1].strip()}')
            allowed.add(n)
    patch='\n'.join(difflib.unified_diff(before.splitlines(),lines,n=1))
    prompt=('Intent: '+plan['diagnosis']+'\nDraft diff:\n'+patch[:5000]+
            '\nDeclarations, definitions and direct calls grouped by function:\n'+'\n'.join(records)+
            '\nGCC syntax and type check:\n'+(check['diagnostics'][:3500] or 'Passed.'))
    instruction=('You are the local C interface reviewer. Check each grouped prototype, definition and every call '
                 'together for compatible return types, parameter types, arity, order and in-scope arguments. '
                 'Respect the coder intent. If consistent, reply KEEP. Otherwise supply your own minimal '
                 'corrections to the numbered lines. Preserve all behavior and the rest of each line. '
                 'Use literal C, no Markdown. For each replacement use exactly:\nLINE 123\nnew complete line\nEND')
    reply=chat(run,instruction,prompt,attempt,900,reasoning=False)
    audit={'symbols':sorted(touched),'sites':records,'draft_check':check,'review_response':reply}
    try:
        corrected=apply_review(source,reply,allowed)
        final_check=compiler_check(corrected) if corrected!=source else check
        if check['ok'] and not final_check['ok']:
            raise ValueError('Reviewer introduced a compiler error')
        audit['applied']=corrected!=source
        audit['final_check']=final_check
    except ValueError as error:
        audit.update(applied=False, rejected_reason=str(error), final_check=check)
        corrected=source
    return corrected.encode(),audit
