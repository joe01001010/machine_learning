"""Publish the results of a local repair continuation graded on both rideshare suites."""
import argparse
import csv
import json
from pathlib import Path
from textwrap import wrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas


def report(root):
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    settings=read(root/'paired_settings.json')
    data=read(root/'paired_results.json')
    previous=read(root.parent/settings['parent_run']/'publication/grading.json')
    lineage=previous['continuation']
    history=data['history']
    reference=history[0]
    last=history[-1]
    retained=history[data['retained_round']]
    first=history[1] if len(history)>1 else None
    frozen=len(read(root/'test_plan.json')['tests'])
    independent=read(root/'rounds/000/independent.json')['total']
    out=root/'publication'
    out.mkdir(exist_ok=True)
    rows=[]
    checkpoint=reference
    for h in history:
        if h['accepted']:
            checkpoint=h
        rows.append({'additional_round':h['round'],'overall_round':lineage['total_rounds']+h['round'],
                     'built':h['build'],'accepted':h['accepted'],'frozen':h['passed'],
                     'independent':len(h['extra_hits']),'retained_frozen':checkpoint['passed'],
                     'retained_independent':len(checkpoint['extra_hits']),'feedback_check':h.get('target','')})
    with (out/'round_scores.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    winner=next((r['additional_round'] for r in rows if r['retained_frozen']==frozen and
                 r['retained_independent']==independent),None)
    compiled=sum(r['built'] for r in rows[1:])
    nr=last['round']
    metrics={'run':root.name,'parent':settings['parent_run'],'frozen_total':frozen,'independent_total':independent,
             'seed':[reference['passed'],len(reference['extra_hits'])],
             'a1':[first['passed'],len(first['extra_hits'])] if first else None,
             'first_fix_success':winner==1 if first else None,'last':[last['passed'],len(last['extra_hits'])],
             'retained':[retained['passed'],len(retained['extra_hits'])],'first_joint_pass_additional_round':winner,
             'first_joint_pass_overall_round':lineage['total_rounds']+winner if winner is not None else None,
             'additional_rounds':nr,'overall_rounds':lineage['total_rounds']+nr,
             'compiled':compiled,'overall_compiled':lineage['total_compiled']+compiled,
             'overall_original_frozen_a1':lineage['original_a1_passed'],
             'proposal_attempts':data['proposal_attempts'],'overall_proposals':lineage['total_proposals']+data['proposal_attempts'],
             'targeted_returns':data['targeted_returns'],'targeted_kickbacks':sum(data['targeted_returns'].values()),
             'overall_targeted_kickbacks':lineage['total_targeted_kickbacks']+sum(data['targeted_returns'].values()),
             'stop_reason':data['stop_reason'],'independent_checks_used_as_feedback':settings['feedback_checks']}
    (out/'grading.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    plt.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for ax,key,total,title in zip(axes,['frozen','independent'],[frozen,independent],
                                  ['Frozen sessions','Independent checks']):
        x=[r['additional_round'] for r in rows]
        ax.step(x,[r['retained_'+key] for r in rows],where='post',color='#05786f',lw=2.5,label='Retained copy')
        ax.scatter(x,[r[key] for r in rows],color='#284764',s=32,label='Graded submission',zorder=3)
        ax.set(title=title,xlabel='Additional round (0 = starting copy)',ylabel='Checks passed',
               ylim=(-.4,total+.8),xlim=(-.4,max(x)+.4))
        if max(x)<=12: ax.set_xticks(x)
        ax.set_yticks(sorted({0,total,len(reference['extra_hits']) if key=='independent' else frozen//2}))
        ax.grid(axis='y',alpha=.2); ax.spines[['right','top']].set_visible(False)
    axes[1].legend(loc='lower right',frameon=False)
    for ext in ('png','svg'):
        fig.savefig(out/f'paired_repair.{ext}',dpi=220)
    plt.close(fig)
    pdf=Canvas(str(out/'paired_repair_report.pdf'),pagesize=letter)
    pdf.setTitle('Local rideshare repair on two graded suites')
    def line(x,y,t,size=10,bold=False):
        pdf.setFillColor(HexColor('#153849'))
        pdf.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
        pdf.drawString(x,y,t)
    def para(y,t):
        for piece in wrap(t,100):
            line(40,y,piece);y-=13
        return y-7
    line(40,745,'Rideshare repair on two graded suites',24,True)
    line(40,718,f"{nr} additional graded rounds  /  {metrics['overall_rounds']} rounds from the original source",13)
    for i,(title,value) in enumerate([
            ('Measure','Observed result'),('Starting scores',f"{metrics['seed'][0]}/{frozen} frozen, {metrics['seed'][1]}/{independent} independent"),
            ('A1 on the first additional submission',f"{first['passed']}/{frozen} frozen, {len(first['extra_hits'])}/{independent} independent" if first else 'Unavailable'),
            ('First-fix success on both suites',('1/1' if winner==1 else '0/1') if first else 'Unavailable'),
            ('Final retained scores',f"{retained['passed']}/{frozen} frozen, {len(retained['extra_hits'])}/{independent} independent"),
            ('First round passing both suites',f"{winner} additional, {metrics['first_joint_pass_overall_round']} overall" if winner is not None else 'Unreached'),
            ('Compiled submissions',f"{compiled}/{nr} additional, {metrics['overall_compiled']}/{metrics['overall_rounds']} overall"),
            ('Proposal attempts and targeted kickbacks',f"{data['proposal_attempts']} attempts, {metrics['targeted_kickbacks']} kickbacks")]):
        y=677-i*21
        if i%2==0:
            pdf.setFillColor(HexColor('#eaf2f0'));pdf.rect(36,y-6,540,20,stroke=0,fill=1)
        line(40,y,title,10,i==0);line(318,y,value,10,i==0)
    pdf.drawImage(str(out/'paired_repair.png'),34,297,width=543,height=201)
    line(40,275,'Feedback and interpretation',13,True)
    y=para(253,f"The agents began from the retained copy after {lineage['total_rounds']} rounds. The coder and interface reviewer ran locally. Each submission was graded against the same {frozen} frozen sessions and {independent} independently authored CLI and file checks. Selection preserved all previously passing cases across both suites.")
    for label in settings['feedback_checks']:
        count=data['targeted_returns'].get(label,0)
        y=para(y,f"{count} targeted {'kickback' if count==1 else 'kickbacks'} for {label.lower()}.")
    y=para(y,'The initially failing independent checks were disclosed to the agents for this phase. Their post-repair scores measure performance on known checks.')
    if (root/'retained_replay.json').exists():
        replay=read(root/'retained_replay.json')
        y=para(y,f"A separate clean build of the retained copy reproduced {sum(replay['frozen'].values())}/{frozen} frozen sessions and {sum(replay['independent'].values())}/{independent} independent checks.")
    line(40,45,root.name,9)
    pdf.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    report(parser.parse_args().run.resolve())
