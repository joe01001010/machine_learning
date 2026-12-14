"""Publish the first unseen grade alongside the archived known-case repair report."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import wrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas


def report(root):
    def read(name):
        return json.loads((root/name).read_text(encoding='utf-8'))
    suite=read('frozen_suite.json')
    result=read('first_grade.json')
    protocol=read('protocol.json')
    malformed=protocol.get('profile')=='malformed'
    parent=root.parent.parent
    historical=json.loads((parent/'publication/grading.json').read_text(encoding='utf-8'))
    rows=[read(c['id']+'.json') for c in suite]
    passed=result['passed']; n=result['total']
    assert sum(r['passed'] for r in rows)==passed and len(rows)==n
    out=root/'publication'
    out.mkdir(exist_ok=True)
    with (out/'case_scores.csv').open('w',encoding='utf-8',newline='') as stream:
        w=csv.writer(stream); w.writerow(['case','family','title','passed','assertions_passed','assertions_total','failing_assertions'])
        for r in rows:
            w.writerow([r['id'],r['family'],r['title'],r['passed'],sum(t['passed'] for t in r['assertions']),
                        len(r['assertions']),' | '.join(t['assertion'] for t in r['assertions'] if not t['passed'])])
    families=protocol['families']
    by_family={f:sum(r['passed'] for r in rows if r['family']==f) for f in families}
    failed=[r for r in rows if not r['passed']]
    denom=protocol['quota_per_family']
    fig,ax=plt.subplots(figsize=(8.6,3.15),layout='constrained')
    ax.barh(families,[denom]*len(families),color='#dae3e5',height=.55)
    vals=[by_family[f] for f in families]
    ax.barh(families,vals,height=.55,color='#08766d')
    for i,value in enumerate(vals): ax.text(denom+.06,i,f'{value}/{denom}',va='center',color='#15354a')
    ax.invert_yaxis();ax.set_xlim(0,denom+.45);ax.set_xticks(range(denom+1));ax.set_xlabel('First-pass sessions passed')
    chart_title='Malformed-input sessions' if malformed else 'Unseen rideshare sessions'
    ax.set_title(f'{chart_title}     {passed}/{n}',loc='left',fontweight='bold')
    ax.spines[['right','top','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    for ext in ('png','svg'): fig.savefig(out/f'unseen_first_pass.{ext}',dpi=220)
    plt.close(fig)
    with TemporaryDirectory() as tmp:
        pdf_path=Path(tmp)/'holdout.pdf'
        c=Canvas(str(pdf_path),pagesize=letter);c.setTitle('Rideshare unseen evaluation')
        def text(y,s,size=10,bold=False,x=42):
            c.setFillColor(HexColor('#16394a'));c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
            c.drawString(x,y,s)
        def para(y,s,width=99):
            for piece in wrap(s,width):
                text(y,piece);y-=14
            return y-7
        text(743,'FIRST-PASS EVALUATION',10,True)
        text(708,'Malformed numeric and survey inputs' if malformed else 'Unseen cases on the 22/22 rideshare copy',23,True)
        text(673,f'First-pass accuracy   {passed}/{n} ({passed/n:.1%})',19,True)
        y=para(645,f"The repaired copy previously passed {sum(historical['retained'])}/22 known cases. The new test agents authored "
               f"{n} fresh sessions. Every new session was graded once after the suite was sealed. No repair feedback or source edits occurred.")
        c.drawImage(str(out/'unseen_first_pass.png'),40,385,530,194)
        text(364,'First-pass findings' if malformed else 'How to interpret the scores',13,True)
        y=342
        if malformed:
            failures_by_family=', '.join(f"{f.lower()} ({sum(r['family']==f for r in failed)})" for f in families
                                         if any(r['family']==f for r in failed))
            y=para(y,f"Failed sessions: {len(failed)} of {n}." + (' Failures by family: '+failures_by_family+'.' if failed else ''))
        y=para(y,f"A session earns one pass only when the program completes successfully and all selected assertions pass. "
               f"{result['assertions_passed']}/{result['assertions_total']} individual assertions passed. A session with several assertions still counts once.")
        y=para(y,f"The designer ({protocol['models']['designer']['root']}) and reviewer ({protocol['models']['reviewer']['root']}) "
               "used local, separate requests with the public requirements and CLI contract. They received no candidate source, prior examples, repair history or program output. "
               + ("The agents supplied invalid tokens and corrections. The harness completed each session and checked retry counts, receipts, report totals and survey results." if malformed
                  else "The host compiled their declarative inputs and evaluated their selected properties against a separate rules-based oracle."))
        y=para(y,f"Each argument and input sequence was checked for exact duplicates against {protocol.get('known_inputs',22)} earlier input sequences and within this suite. "
               "The agents designed three sessions per requirement family. A perfect score on a family covers only the behaviors asserted in those three sessions.")
        retry_checks=sorted({t['assertion'].removesuffix(' retry count') for row in rows for t in row['assertions']
                             if t['assertion'].endswith(' retry count')})
        y=para(y,"Retry diagnostics directly counted in this sample: "+(', '.join(retry_checks) or 'none')+
               ". The primary accuracy denominator is the number of sessions. Multiple assertions in one session share inputs and execution.")
        y=para(y,f"Repair rounds and requirement kickbacks in this evaluation: 0. First-fix success is inapplicable because no fixes were attempted. "
               f"The earlier run reached its joint 22/22 in round {historical['first_joint_pass_overall_round']}.")
        y=para(y,'Frozen suite SHA-256  '+result['suite_sha256'])
        y=para(y,'Candidate SHA-256  '+result['source_sha256'])
        text(43,'Earlier grading reports follow the new case results.' if malformed else 'The original repair report follows the new case results.',9)
        c.showPage()
        for i,(r,case) in enumerate(zip(rows,suite)):
            if i%6==0:
                if i: c.showPage()
                text(744,'First-pass case results',21,True)
                text(722,f"Sessions {i+1} through {min(i+6,len(rows))}",11)
                y=682
            status='PASS' if r['passed'] else 'FAIL'
            hits=sum(t['passed'] for t in r['assertions'])
            text(y,f"{r['id']}    {status}    |    {hits}/{len(r['assertions'])} assertions",11,True);y-=16
            if malformed:
                challenge=case['challenge']
                description=f"{r['family']} | {challenge['field']} input. Rejected tokens: "+', '.join(repr(v) for v in challenge['rejected'])+f". Correction: {challenge['replacement']!r}."
            elif not case['orgs']:
                description='Two unsuccessful administrator logins, followed by exit before organization setup.'
            else:
                distances=', '.join(ride['miles'] for ride in case['rides']) or 'none'
                names=', '.join(org[0] for org in case['orgs'])
                timing='normal duration' if case['minutes'] is None else f"{case['minutes']}-minute override"
                description=f"Setup order: {names}. Ride distances: {distances}. Timing: {timing}."
            y=para(y,description)
            if malformed:
                retry=next(t for t in r['assertions'] if t['assertion'].endswith(' retry count'))
                y=para(y,f"Retry messages expected: {retry['expected']}. Observed: {retry['actual']}.")
            else:
                y=para(y,'Selected checks: '+', '.join(p.replace('_',' ') for p in dict.fromkeys(case['checks'])))
            misses=[t for t in r['assertions'] if not t['passed']]
            if misses:
                y=para(y,'Failed: '+', '.join(t['assertion'] for t in misses),99)
                if malformed and case['challenge']['field']=='survey':
                    stdout=r['execution']['stdout'].partition('Do you want to rate your rideshare experience?')[2]
                    before_menu=stdout.partition('Enter the name of the ride share you want to use.')[0]
                    if retry['actual']=='0' and 'Enter your rating for' in before_menu:
                        y=para(y,'The program entered the rating questions immediately. The corrected consent token then triggered a rating error.')
                    elif retry['actual']=='0' and 'No Ratings Currently' in ''.join(r['files'].values()):
                        y=para(y,'The program skipped the survey. The report file contained "No Ratings Currently" after the supplied correction and four scores.')
            y-=8
            if i%6==5 or i==len(rows)-1:
                text(40,'The case evidence includes the exact inputs, expected and observed values, output, and report files.',9)
        c.save()
        previous=parent/protocol.get('previous_report','publication/paired_repair_report.pdf')
        with pymupdf.open(pdf_path) as merged, pymupdf.open(previous) as earlier:
            merged.insert_pdf(earlier)
            merged.set_metadata({'title':'Local rideshare repair and unseen first-pass evaluation'})
            merged.save(out/'rideshare_updated_report.pdf')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path)
    report(parser.parse_args().run.resolve())
