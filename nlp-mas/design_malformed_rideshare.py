"""Blind local design of malformed-input sessions for the existing first-pass grader."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import shutil
from urllib.request import urlopen

from unseen_rideshare import BASE, array, ask, digest, now, obj, previously_disclosed, read, save
from unseen_sessions import compile_case


FAMILIES = {
    'Organization prices': (['base', 'per-minute', 'per-mile', 'minimum'],
                            ['numeric prefix and junk', 'malformed punctuation', 'nonnumeric text']),
    'Trip distances': (['miles'], ['numeric prefix and junk', 'malformed punctuation', 'nonnumeric text']),
    'Survey consent': (['survey'], ['invalid word beginning with y', 'invalid word beginning with n', 'non-letter response']),
    'Survey scores': (['safety', 'cleanliness', 'comfort', 'test'],
                      ['nonintegral decimal', 'integer prefix and junk', 'nonnumeric text']),
}
PRICE_FIELDS = FAMILIES['Organization prices'][0]
RATING_FIELDS = FAMILIES['Survey scores'][0]
CHECKS = ['retries', 'receipts', 'file_totals', 'ratings']
TOKEN_FORMS = {'numeric prefix and junk': '[0-9]{1,2}[A-Za-z]{1,5}',
               'malformed punctuation': '[0-9]{1,2},[0-9]{1,2}',
               'nonnumeric text': '[A-Za-z]{3,9}',
               'invalid word beginning with y': '[yY][a-z]{1,6}',
               'invalid word beginning with n': '[nN][a-z]{1,6}',
               'non-letter response': '[0-9!?]{1,3}',
               'nonintegral decimal': '[1-4][.][1-9]',
               'integer prefix and junk': '[1-5][A-Za-z]{1,5}'}


def design_case(draft, family, index):
    field, bad, replacement = draft['field'], draft['rejected'], draft['replacement']
    if any(not re.fullmatch(r'[!-~]{1,16}', token) or '|' in token for token in [*bad, replacement]):
        raise ValueError('Use single printable tokens without whitespace or pipes.')
    if len(set(bad)) != len(bad):
        raise ValueError('Use different rejected tokens within the case.')
    if field != 'survey':
        for token in bad:
            try:
                n = Decimal(token)
            except InvalidOperation:
                continue
            if field in RATING_FIELDS and n.is_finite() and n != n.to_integral_value():
                continue
            raise ValueError('Use lexically malformed numbers, or nonintegral decimals for ratings.')
        if not re.fullmatch(r'\d+(?:\.\d{1,2})?', replacement):
            raise ValueError('Use a plain decimal or integer for the corrected numeric value.')
    sequence = '|'.join([*bad, replacement])
    name = draft['organization']
    prices = ['2.00', '0.50', '1.00', '2.50']
    if field in PRICE_FIELDS:
        prices[PRICE_FIELDS.index(field)] = sequence
    consent = sequence if field == 'survey' else 'y'
    ratings = ['4', '3', '5', '2'] if consent.split('|')[-1].lower() == 'y' else []
    if field in RATING_FIELDS:
        ratings[RATING_FIELDS.index(field)] = sequence
    case = {'id': f'M{index:02d}', 'family': family, 'title': draft['title'],
            'intent': draft['intent'], 'challenge': {'field': field, 'rejected': bad, 'replacement': replacement},
            'login': [['a', 'b']], 'minutes': 8, 'orgs': [[name, *prices]],
            'rides': [dict(select=name, miles=sequence if field == 'miles' else '6.0', survey=consent, ratings=ratings)],
            'checks': CHECKS, 'shutdown': name}
    args, stdin, _, _, errors = compile_case(case)
    if sum(errors.values()) != len(bad):
        raise ValueError('Each proposed bad token must require a retry and the replacement must be valid.')
    return case, (tuple(args), stdin)


def design(candidate, resume=None):
    root = candidate/'unseen'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root.mkdir(parents=True)
    print(root, flush=True)
    previous = read(candidate/'test_plan.json')['tests'] + previously_disclosed()
    seen = {(tuple(c['args']), c['stdin']) for c in previous}
    earlier_suites = sorted(root.parent.glob('*/frozen_suite.json'))
    for suite in earlier_suites:
        for c in read(suite):
            args, stdin, *_ = compile_case(c)
            seen.add((tuple(args), stdin))
    models = {}
    for role, port in [('designer', 8006), ('reviewer', 8000)]:
        with urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=15) as res:
            models[role] = json.load(res)['data'][0]
    specs = (BASE/'rideshare_v1_requirements.txt').read_text()
    graded_suites = [s for s in earlier_suites if (s.parent/'publication/rideshare_updated_report.pdf').is_file()]
    prior_report = (graded_suites[-1].parent/'publication/rideshare_updated_report.pdf'
                    if graded_suites else candidate/'publication/paired_repair_report.pdf')
    protocol = {'started': now(), 'candidate_hash_from_prior_replay': read(candidate/'retained_replay.json')['source_sha256'],
                'profile': 'malformed', 'families': list(FAMILIES), 'focus': FAMILIES, 'quota_per_family': 3,
                'known_inputs': len(seen), 'previous_report': str(prior_report.relative_to(candidate)),
                'requirements': specs, 'models': models, 'checks': CHECKS,
                'scoring': 'Every session must exit cleanly, issue the expected number of diagnostics, and preserve the corrected receipt, totals and survey state.'}
    save(root/'protocol.json', protocol)
    scripts = ['design_malformed_rideshare.py', 'unseen_rideshare.py', 'unseen_sessions.py']
    for script in scripts:
        shutil.copyfile(BASE/script, root/script)
    cases = []
    if resume:
        resume=resume.resolve()
        if resume.parent!=root.parent or (resume/'seal.json').exists() or (resume/'first_grade_start.json').exists():
            raise ValueError('Resume requires an incomplete, ungraded design for this candidate.')
        save(root/'design_provenance.json', {'previous_design': resume.name})
        for path in sorted(resume.glob('M??_design.json')):
            case=read(path)
            args,stdin,*_=compile_case(case)
            assert case['id']==f'M{len(cases)+1:02d}' and (tuple(args),stdin) not in seen
            seen.add((tuple(args),stdin))
            cases.append(case)
            save(root/path.name,case)
    for family, (fields, focuses) in FAMILIES.items():
        carried=[c for c in cases if c['family']==family]
        used_tokens = {t for c in carried for t in c['challenge']['rejected']}
        for focus in focuses[len(carried):]:
            unused_fields=[f for f in fields if not any(c['challenge']['field']==f for c in cases)]
            corrected={'type':'string','enum':list('yYnN')} if fields==['survey'] else (
                {'type':'string','pattern':'^[1-5]$'} if fields==RATING_FIELDS else
                {'type':'string','pattern':'^[1-9][.][0-9]$'})
            schema = obj({'field': {'type': 'string', 'enum': unused_fields or fields},
                          'organization': {'type': 'string','pattern':'^[A-Z][a-z]{2,11}$'},
                          'title': {'type': 'string','minLength':4,'maxLength':80},
                          'intent': {'type': 'string','minLength':8,'maxLength':180},
                          'rejected': array({'type': 'string','pattern':'^'+TOKEN_FORMS[focus]+'$'}, 1, 1),
                          'replacement': corrected})
            feedback = ''
            for attempt in range(12):
                prompt = (specs + f'\nDesign one independent malformed-input test for {family}. Focus: {focus}. '
                          'Choose a short alphabetic organization name, the input field, one or two unambiguously invalid '
                          'single tokens and a valid replacement. Every rejected token should be malformed, not just out of range. '
                          'The host supplies normal login, one corrected ride, a deterministic 8-minute duration, report and shutdown. '
                          'Require exact diagnostic count, a correct receipt, totals and ratings. Use a corrected distance with at most '
                          'one decimal place. Survey consent must recover to a single y, Y, n or N. Survey scores recover to an integer 1..5. '
                          f'Choose new rejected tokens beyond {sorted(used_tokens)}. Prior design feedback: {feedback}')
                try:
                    draft = ask(root, 'designer', models['designer']['id'], 8006, 'Author a single black-box challenge using the input form.',
                                prompt, 7821+len(cases)*19+attempt, 550, schema)
                    case, key = design_case(draft, family, len(cases)+1)
                    bad = set(draft['rejected'])
                    if key in seen or used_tokens & bad:
                        raise ValueError('Choose fresh rejected tokens for this family and a new session.')
                    verdict = ask(root, 'reviewer', models['reviewer']['id'], 8000, 'Review a proposed black-box test against the public requirements.',
                                  specs + '\nRequested focus: '+focus+'\n'+json.dumps(case['challenge'])+
                                  '\nAre these tokens invalid for the named field, the correction valid, and the focus exercised? '
                                  'The harness checks retries and resulting state. Answer briefly.',
                                  119, 220, obj({'approve': {'type':'boolean'}, 'reason': {'type':'string','maxLength':200}}))
                    if not verdict['approve']:
                        raise ValueError(verdict['reason'])
                except (ValueError, KeyError, ArithmeticError) as error:
                    feedback = str(error)
                    continue
                cases.append(case)
                seen.add(key)
                used_tokens.update(bad)
                save(root/(case['id']+'_design.json'), case)
                print(case['id'], family, 'approved', flush=True)
                break
            else:
                raise RuntimeError(f'Could not approve {focus}: {feedback}')
    save(root/'frozen_suite.json', cases)
    save(root/'seal.json', {'frozen_at': now(), 'sha256': {
         name: digest((root/name).read_bytes()) for name in ['protocol.json', 'frozen_suite.json', *scripts]}})
    print('Suite frozen', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    design(args.candidate.resolve(),args.resume)
