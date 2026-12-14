"""Render a standalone local-only research report and slide figure from archived evaluations."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from textwrap import wrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


def make_report(root, baseline=None):
    load = lambda path: json.loads((root/path).read_text(encoding='utf-8'))
    data = load('autonomous_results.json')
    lineage=load('continuation.json') if (root/'continuation.json').is_file() else None
    if lineage and baseline is None:
        baseline=root.parent/lineage['parent_run']
    history = data['history']
    tests = load('test_plan.json')['tests']
    ids = {t['test_case_id']:t['requirement_id'] for t in tests}
    final = history[data['retained_round']]
    last = history[-1]
    n = len(tests)
    first = history[1] if len(history)>1 else None
    winner = next((r['round'] for r in history if r['accepted'] and r['passed']==n),None)
    first_at_best=next(r['round'] for r in history if r['accepted'] and r['passed']==final['passed'])
    extra = load(f"additional_round_{final['round']:03d}.json")
    out = root/'publication'
    requirements = load('requirements.json')
    cohorts = {r['requirement_id']: {t for t in ids if ids[t]==r['requirement_id']} for r in requirements}
    out.mkdir(exist_ok=True)
    rows = []
    kicks = Counter()
    presented = Counter()
    settings = load('repair_settings.json') if (root/'repair_settings.json').exists() else {}
    edit_mode=settings.get('edit_mode','function')
    full_source = edit_mode in ('full-source','anchored','traced','interface')
    audits=[]
    retained = 0
    for r in history:
        if r['accepted']:
            retained = r['round']
        if r['parent'] is not None:
            parent_hits = set(history[r['parent']]['hits'])
            kicks.update({ids[t] for t in ids if t not in parent_hits})
            presented.update({ids[t] for t in r['plan'].get('feedback_cases', [])})
        rows.append({'round':r['round'],'parent':r['parent'],'built':r['build'],'accepted':r['accepted'],
            'passed':r['passed'],'total':n,'executed':n if r['build'] else 0,
            'retained_round':retained,'retained_passed':history[retained]['passed']})
        if edit_mode=='interface':
            audit=load(Path(r['plan']['interface_review'])/'review.json') if r['parent'] is not None else None
            if audit:
                audits.append(audit)
            rows[-1].update(draft_typecheck=audit['draft_check']['ok'] if audit else None,
                            reviewer_edited=audit['applied'] if audit else None,
                            reviewed_typecheck=audit['final_check']['ok'] if audit else None)
    with (out/'round_scores.csv').open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    with (out/'requirement_returns.csv').open('w',newline='',encoding='utf-8') as stream:
        w=csv.writer(stream); w.writerow(['requirement','text','open_at_handoff','presented_to_coder',
                                         'retained_passed','cases'])
        for r in requirements:
            rid=r['requirement_id']
            w.writerow([rid,r['text'],kicks[rid],presented[rid] if full_source else '',
                        len(cohorts[rid].intersection(final['hits'])),len(cohorts[rid])])
    summary={'run':root.name,'model':load('local_models.json')['data'][0]['root'],
             'edit_mode':edit_mode,'seed_sha256':data['seed_sha256'],
             'frozen_plan_sha256':load('test_plan.json')['sha256'],'test_count':n,
             'seed_passed':history[0]['passed'],'a1_passed':first['passed'] if first else None,
             'first_fix_success':first['passed']==n if first else None,'submitted_rounds':len(history)-1,
             'proposal_attempts':data.get('proposal_attempts'),'compiled_submissions':sum(r['build'] for r in history[1:]),
             'retained_round':final['round'],'retained_passed':final['passed'],'first_round_at_retained_score':first_at_best,
             'last_passed':last['passed'],
             'first_full_pass_round':winner,'outstanding_requirement_returns':sum(kicks.values()),
             'presented_requirement_returns':sum(presented.values()) if full_source else None,
             'fresh_draft_kickbacks':0,'fresh_draft_review_performed':False,
             'additional_passed':extra['passed'],'additional_total':extra['total'],
             'budget':data['repair_budget'],'stop_reason':data.get('stop_reason')}
    build_errors=Counter()
    for row in history[1:]:
        if not row['build']:
            error=re.search(r'\berror: (.+)',row['diagnostic'])
            build_errors[error[1] if error else 'Other compiler or linker failure']+=1
    summary['first_build_errors']=dict(build_errors.most_common())
    if edit_mode=='interface':
        summary['interface_review']={
            'graded_submissions_reviewed':len(audits),'reviewer_edited':sum(a['applied'] for a in audits),
            'draft_typecheck_passed':sum(a['draft_check']['ok'] for a in audits),
            'reviewed_typecheck_passed':sum(a['final_check']['ok'] for a in audits),
            'failed_drafts_corrected':sum(not a['draft_check']['ok'] and a['final_check']['ok'] for a in audits)}
    if baseline:
        prior_plan=json.loads((baseline/'test_plan.json').read_text(encoding='utf-8'))
        seed_round=lineage['parent_retained_round'] if lineage else 0
        if lineage and baseline.name!=lineage['parent_run']:
            raise ValueError('Continuation baseline must be the archived parent run.')
        prior_seed=(baseline/'rounds'/f'{seed_round:03d}'/'source/rideshare.c').read_bytes()
        if prior_plan['tests']!=tests or hashlib.sha256(prior_seed).hexdigest()!=data['seed_sha256']:
            raise ValueError('Local comparison requires identical original source and frozen tests.')
        previous_file=baseline/'publication/grading.json'
        if previous_file.exists():
            prior=json.loads(previous_file.read_text(encoding='utf-8'))
            comparison={k:prior[k] for k in ('a1_passed','last_passed','first_fix_success',
                                               'compiled_submissions','retained_passed','additional_passed')}
            comparison['graded_submissions']=prior['submitted_rounds']
        else:
            prior=json.loads((baseline/'metrics.json').read_text(encoding='utf-8'))['grading']
            comparison={'a1_passed':prior['a1']['numerator'],'last_passed':prior['accuracy']['numerator'],
                        'first_fix_success':prior['first_fix_success']['value'],
                        'graded_submissions':len(list((baseline/'rounds').glob('*/source')))-1}
        summary['previous_local_run']={'run':baseline.name,**comparison}
        if lineage:
            summary['continuation']={**lineage,'total_rounds':lineage['prior_submissions']+last['round'],
                'total_round_first_full_pass':lineage['prior_submissions']+winner if winner is not None else None,
                'total_compiled':prior['compiled_submissions']+summary['compiled_submissions'],
                'total_targeted_kickbacks':prior['presented_requirement_returns']+sum(presented.values()),
                'total_proposals':lineage['prior_proposals']+data['proposal_attempts'],
                'original_a1_passed':prior['a1_passed'],'original_first_fix_success':prior['first_fix_success']}
    (out/'grading.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    trials=[]
    for archive in sorted(root.parent.glob('*/autonomous_results.json')):
        if archive.parent.name>root.name or not (archive.parent/'local_models.json').is_file():
            continue
        trial=json.loads(archive.read_text(encoding='utf-8'))
        if trial.get('protocol')!='fixed_agent_only' or trial.get('seed_sha256')!=data['seed_sha256']:
            continue
        plan=json.loads((archive.parent/'test_plan.json').read_text(encoding='utf-8'))
        if plan['tests']!=tests:
            continue
        h=trial['history']
        model=json.loads((archive.parent/'local_models.json').read_text(encoding='utf-8'))['data'][0]['root']
        settings_path=archive.parent/'repair_settings.json'
        mode=json.loads(settings_path.read_text())['edit_mode'] if settings_path.exists() else 'function'
        trials.append({'run':archive.parent.name,'model':model,'edit_mode':mode,'submitted':len(h)-1,
                       'first_passed':h[1]['passed'] if len(h)>1 else None,'last_passed':h[-1]['passed'],
                       'retained_passed':h[trial['retained_round']]['passed'],'total':n,
                       'stop_reason':trial.get('stop_reason','unrecorded')})
    if trials:
        with (out/'local_trials.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=trials[0]);writer.writeheader();writer.writerows(trials)
    ink='#17344a'; teal='#08746c'; amber='#aa5629'
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(10,4.6)); fig.subplots_adjust(left=.1,right=.97,bottom=.19,top=.78)
    fig.text(.055,.92,'Local-agent repair of rideshare_v1',fontsize=22,weight='bold',color=ink)
    fig.text(.055,.845,'Frozen end-to-end sessions passed at each submission',fontsize=14,color=ink)
    ax.step([r['round'] for r in rows],[r['retained_passed'] for r in rows],where='post',lw=2,color=teal,label='Retained version')
    for built,marker,color,label in [(True,'o',teal,'Compiled candidate'),(False,'x',amber,'Build failure')]:
        group=[r for r in rows if r['built']==built]
        if group: ax.scatter([r['round'] for r in group],[r['passed'] for r in group],marker=marker,color=color,s=39,label=label)
    ax.set(ylim=(-.9,n+1),xlim=(-.5,len(rows)-.5),xlabel='Additional repair round (0 = retained checkpoint)' if lineage
           else 'Submitted repair round (0 = original source)',ylabel='Sessions passed')
    ax.set_yticks(sorted({0, 4, 8,12,n}));ax.grid(axis='y',alpha=.2)
    ax.spines[['right','top']].set_visible(False);ax.legend(loc='best',frameon=False,ncol=2)
    for ext in ('png','svg'):
        fig.savefig(out/f'local_repair.{ext}',dpi=240,facecolor='white')
    plt.close(fig)

    c=Canvas(str(out/'local_repair_report.pdf'),pagesize=(612,792));c.setTitle('Autonomous rideshare repair experiment')
    def text(x,y,s,size=10,color=ink,bold=False):
        c.setFillColor(HexColor(color));c.setFont('Helvetica-Bold' if bold else 'Helvetica',size);c.drawString(x,y,s)
    def paragraph(y,s,width=100):
        for line in wrap(s,width):
            text(42,y,line);y-=14
        return y-7
    def footer(page):
        text(42,34,'RIDESHARE_V1   /   LOCAL MODEL EXPERIMENT',9,teal,True);text(542,34,f'{page} / 3',9)
    def grade(r):
        return f"{r['passed']}/{n} ({r['passed']/n:.1%})"
    text(42,748,'SOFTWARE REPAIR EXPERIMENT',10,teal,True)
    text(42,712,'Continuation from the retained copy' if lineage else 'Repair with executable feedback',25,ink,True)
    text(42,684,f"{len(history)-1} local submissions   /   {n} frozen sessions   /   7 additional checks",13)
    scores=[
        ('Measure','Observed result'),('Seed accuracy',grade(history[0])),
        ('A1 (first submitted repair)',grade(first) if first else 'Unavailable'),
        ('First-fix success', ('1/1' if first['passed']==n else '0/1') if first else 'Unavailable'),
        ('Last submission accuracy',grade(last)),('Retained version accuracy',grade(final)),
        ('First round reaching full accuracy',str(winner) if winner is not None else 'Unreached'),
        ('Additional checks on retained version',f"{extra['passed']}/{extra['total']}"),
        ('Requirements open across repair handoffs',str(sum(kicks.values())))]
    if full_source:
        scores.append(('Requirement kickbacks shown to the coder',str(sum(presented.values()))))
    for i,(left,right) in enumerate(scores):
        y=643-i*20
        if i%2==0: c.setFillColor(HexColor('#e9f2f0'));c.rect(38,y-6,536,20,fill=1,stroke=0)
        text(44,y,left,10,bold=i==0);text(350,y,right,10,bold=i==0)
    c.drawImage(str(out/'local_repair.png'),40,183,532,245)
    text(42,167,'Interpretation',13,teal,True)
    y=paragraph(147,f"The seed passed {history[0]['passed']} sessions. The best retained score was first observed at round {first_at_best}. "
              f"{sum(r['build'] for r in history[1:])} of {last['round']} submitted repairs compiled. "
              + (f"The coder made {data['proposal_attempts']} proposal attempts. " if full_source else '') +
              "A failed compilation earns zero session credit. The additional checks were excluded from candidate selection. "
              "These percentages describe one trajectory on one application.")
    if build_errors:
        issue,count=build_errors.most_common(1)[0]
        issue=issue.replace('‘',"'").replace('’',"'")
        if count==1:
            paragraph(y,f"Each of the {sum(build_errors.values())} failed builds reported a different first compiler error.")
        else:
            paragraph(y,f"The most common first compiler error occurred in {count} submissions ({issue[:84]}).")
    footer(1);c.showPage()
    text(42,746,'Methods and evidence',23,ink,True);y=710
    model=(load('local_models.json')['data'][0]['root'] if (root/'local_models.json').is_file()
           else load('manifest.json')['shared_model'])
    strategy={'full-source':'The coder sees numbered source, requirements and failure excerpts. It can edit several line ranges in one submission.',
              'function':'An output mismatch guides function selection. A local coder proposes replacement C functions.',
              'interface':'The local coder receives traced failure evidence. Before grading, a separate local reviewer sees candidate declarations, definitions and direct calls together with GCC type diagnostics. Its edits and original drafts are archived. A round counts the version submitted after review.',
              'anchored':'The coder sees the full source and one failing session at a time. The controller uses transcript and file differences to choose feedback. The coder quotes existing C lines and supplies replacements, with compiler errors and prior attempts available.',
              'traced':'On Linux the tester replays one failed session using ltrace and maps output calls to C source with addr2line. The coder sees the first mismatch, runtime call sites when available, source and prior outcomes. It supplies literal C patches.'}[edit_mode]
    checkpoint_note=(' The run resumed after round 1 following a change to how the reviewer verifies suspected '
                     'test-specific literals.' if (root/'repair_pipeline_resumed.py').exists() else '')
    if edit_mode=='interface' and (root/'repair_pipeline_resumed.py').exists():
        checkpoint_note=' The pipeline resumed from saved state. Existing builds and executions were reused for pending decisions.'
    topics=[
        ('Inputs and authorship',f'The original C source, 11 approved requirements and 15 pre-existing CLI sessions were reused. All candidate C code came from the local {model} via vLLM. Only disposable snapshots were edited. The additional seven CLI and report-file checks stayed outside model feedback.'),
        ('Repair loop',strategy+' GCC compiles submissions. Each frozen session runs in a fresh directory. Retained changes preserve passing cases and pass a shortcut review. Transcript similarity and matching-prefix length break ties in pass count.'+checkpoint_note),
        ('Counting','Round 0 is the unedited seed. Every source submitted for grading counts, including compilation failures and candidates discarded by checkpoint selection. A1 measures the first submission. First-fix success requires 15/15 on that submission. Last submission and retained accuracy are reported separately. A model call or an unparsable proposal is not a graded submission.'),
        ('Feedback returns','The open count sums distinct failing requirements in the parent of each submission. '+('The presented count sums distinct requirements whose failure examples reached the coder for each graded submission. A requirement can recur across rounds. ' if full_source else '')+'The requirements were frozen for this run. The inherited intake recorded zero draft revisions.'),
        ('Limitations',f"The run had a {data['repair_budget']}-candidate budget. "
         +('The recorded stopping reason was "'+data['stop_reason'].rstrip('.')+'". ' if data.get('stop_reason') else '')+
         "Pipeline development used earlier runs on this benchmark. Model choice and pipeline changes can affect scores. A single trajectory cannot isolate their effects. The grader allows multiple normal travel durations.")]
    if audits:
        evidence=summary['interface_review']
        topics.insert(2,('Interface review outcomes',f"The reviewer inspected all {len(audits)} graded drafts and edited "
                    f"{evidence['reviewer_edited']}. GCC accepted {evidence['draft_typecheck_passed']} drafts before review "
                    f"and {evidence['reviewed_typecheck_passed']} afterwards in its syntax and type check. "
                    "The full build and behavioral grade followed review."))
    if lineage:
        topics[0]=('Inputs and authorship',f"The seed is the retained C source from round {lineage['parent_retained_round']} "
                   f"of {lineage['parent_run']}. It passed {lineage['prior_passed']}/{n} at intake. The local {model} "
                   "authored the edits on a separate copy. The same 11 requirements and 15 frozen sessions were reused. "
                   "Only the frozen failures supplied feedback. Seven additional checks were reserved for evaluation.")
    for title,body in topics:
        text(42,y,title,12,teal,True);y=paragraph(y-18,body,104)-9
    text(42,y,'Artifacts',12,teal,True);y-=18
    text(42,y,root.name,10)
    text(42,y-17,'Seed SHA-256   '+data['seed_sha256'],8)
    text(42,y-34,'round_scores.csv   /   requirement_returns.csv   /   archived build logs and session output',9)
    footer(2);c.showPage()
    text(42,746,'Returns by requirement',23,ink,True)
    paragraph(711,'Each row shows how often a requirement was open during repair, how often its feedback '
              'was presented when recorded, and how many of its frozen cases passed on the retained version.')
    for x,label in [(44,'ID'),(116,'Frozen cases passed'),(270,'Open at handoff'),(414,'Presented to coder')]:
        text(x,638,label,10,teal,True)
    for index,r in enumerate(requirements):
        rid=r['requirement_id']
        y=612-index*22
        if index%2==0:
            c.setFillColor(HexColor('#e9f2f0'));c.rect(38,y-6,536,20,fill=1,stroke=0)
        text(44,y,rid)
        text(116,y,f"{len(cohorts[rid].intersection(final['hits']))}/{len(cohorts[rid])}")
        text(270,y,str(kicks[rid]))
        text(414,y,str(presented[rid]) if full_source else 'Unrecorded')
    y-=45
    text(42,y,'Additional checks',13,teal,True)
    seed_extra=load('additional_round_000.json')
    y=paragraph(y-21,f"The starting source passed {seed_extra['passed']} of {seed_extra['total']} additional checks. "
                f"The retained source passed {extra['passed']} of {extra['total']}. Each check executes a separate "
                "session and evaluates its specified outputs or report files.")-6
    for check in extra['cases']:
        text(44,y,'PASS' if check['passed'] else 'FAIL',9,teal if check['passed'] else amber,True)
        text(92,y,check['label'],9)
        y-=16
    if lineage:
        y-=10
        text(42,y,'Rounds from the original source',12,teal,True)
        combined=summary['continuation']
        paragraph(y-18,f"The parent run used {lineage['prior_submissions']} rounds. This continuation used "
                  f"{last['round']} more, for {combined['total_rounds']} in total. The original first submission "
                  f"passed {combined['original_a1_passed']}/{n}. The first continuation submission passed "
                  f"{summary['a1_passed']}/{n}. The final retained copy passed {final['passed']}/{n}.")
    elif baseline:
        y-=10
        text(42,y,'Earlier local-only run',12,teal,True)
        old=summary['previous_local_run']
        comparison_text=(f" The earlier run compiled {old['compiled_submissions']}/{old['graded_submissions']} submissions and "
                         f"retained {old['retained_passed']}/{n}. This run compiled {summary['compiled_submissions']}/{last['round']} "
                         f"and retained {final['passed']}/{n}." if 'compiled_submissions' in old else '')
        paragraph(y-18,f"Using the same seed and frozen cases, the earlier local run scored {old['a1_passed']}/{n} "
                  f"on its first submission and {old['last_passed']}/{n} on its last across {old['graded_submissions']} repairs. "
                  f"This run scored {summary['a1_passed']}/{n} and {last['passed']}/{n}, respectively. "
                  +comparison_text+f" Reference run {baseline.name}.")
    footer(3);c.save()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--local-baseline',type=Path,help='Earlier unassisted run with metrics on the same frozen tests.')
    args=p.parse_args()
    make_report(args.run.resolve(),args.local_baseline)
