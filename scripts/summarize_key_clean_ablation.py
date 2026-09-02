from __future__ import annotations
import json, html
from pathlib import Path
from collections import defaultdict
from datetime import datetime

ROOT=Path('/Users/anitaleungxx/Desktop/story_add')
JOBS=['locomo_conv1','locomo_conv2','halumem_user0','halumem_user1','story_trace1','story_trace3']
DATASET={'locomo_conv1':'LoCoMo','locomo_conv2':'LoCoMo','halumem_user0':'HaluMem','halumem_user1':'HaluMem','story_trace1':'Novel','story_trace3':'Novel'}
BASE=ROOT/'outputs/opus_writer_2x2/final_round2/refine_v2_coverage_chain'
NEW=ROOT/'outputs/opus_round2_key_clean_ablation/qa_4o/claude-opus-4-7-keyclean-v1'
SNAP=ROOT/'outputs/opus_round2_key_clean_ablation/snapshots'
OUT=ROOT/'outputs/opus_round2_key_clean_ablation'

def load_json(path):
    return json.load(open(path, encoding='utf-8'))

def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding='utf-8') if line.strip()]

def pct(x): return f'{x*100:.1f}%'

def pp(x): return f'{x*100:+.1f} pp'

def example(bd,nd,qid):
    b=bd[qid]; n=nd[qid]
    return {
        'question_id':qid,
        'question':n.get('question',''),
        'gold':n.get('gold_answer',[]),
        'baseline_pred':b.get('predicted_answer',''),
        'clean_pred':n.get('predicted_answer',''),
        'clean_memory_sample':[m.get('text','') for m in n.get('selected_memories',[])[:2]],
    }


rows=[]
flips={}
for job in JOBS:
    bsum=load_json(BASE/job/'memory_only/claude-opus-4-7'/job/'score_summary_answerhistory.json')
    nsum=load_json(NEW/job/'score_summary_answerhistory.json')
    bqa=load_jsonl(BASE/job/'memory_only/claude-opus-4-7'/job/'qa_results.jsonl')
    nqa=load_jsonl(NEW/job/'qa_results.jsonl')
    bd={r['question_id']:r for r in bqa}; nd={r['question_id']:r for r in nqa}
    up=[]; down=[]
    for qid in bd:
        if bd[qid]['llm_score']==0 and nd[qid]['llm_score']==1: up.append(qid)
        if bd[qid]['llm_score']==1 and nd[qid]['llm_score']==0: down.append(qid)
    rep=load_json(SNAP/job/'transform_report.json')
    rows.append({
        'job':job,'dataset':DATASET[job],'count':bsum['count'],
        'baseline_acc':bsum['llm_accuracy'],'clean_acc':nsum['llm_accuracy'],'delta':nsum['llm_accuracy']-bsum['llm_accuracy'],
        'base_correct':round(bsum['llm_accuracy']*bsum['count']),'clean_correct':round(nsum['llm_accuracy']*nsum['count']),
        'up':len(up),'down':len(down),
        'orig_parent':rep['original_parent_count'],'clean_parent':rep['clean_parent_count'],
        'orig_child':rep['original_child_count'],'clean_child':rep['clean_child_count'],
        'dups':rep['duplicate_children_removed'],
    })
    flips[job]={'up':[example(bd,nd,qid) for qid in up[:3]], 'down':[example(bd,nd,qid) for qid in down[:3]]}

def aggregate(js):
    count=sum(r['count'] for r in rows if r['job'] in js)
    bc=sum(r['baseline_acc']*r['count'] for r in rows if r['job'] in js)
    nc=sum(r['clean_acc']*r['count'] for r in rows if r['job'] in js)
    return {'count':count,'baseline_acc':bc/count,'clean_acc':nc/count,'delta':nc/count-bc/count}

by_ds={ds:aggregate([r['job'] for r in rows if r['dataset']==ds]) for ds in ['LoCoMo','HaluMem','Novel']}
overall_micro=aggregate(JOBS)
overall_macro={
    'baseline_acc':sum(r['baseline_acc'] for r in rows)/len(rows),
    'clean_acc':sum(r['clean_acc'] for r in rows)/len(rows),
}
overall_macro['delta']=overall_macro['clean_acc']-overall_macro['baseline_acc']
report={'generated_at':datetime.now().isoformat(timespec='seconds'), 'variant':'opus_round2_key_clean_ablation_v1', 'job_rows':rows, 'dataset_aggregates':by_ds, 'overall_micro':overall_micro, 'overall_macro':overall_macro, 'flips':flips}
(OUT/'key_clean_ablation_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

style='''
:root{--bg:#f7f3ea;--ink:#1e201c;--muted:#6e6a60;--line:#d8cfbd;--card:#fffaf0;--good:#0b7a53;--bad:#b43a32;--accent:#345c72;}
body{margin:0;background:radial-gradient(circle at top left,#fff8d8 0,#f7f3ea 35%,#efe6d6 100%);color:var(--ink);font-family:Georgia,'Times New Roman',serif;line-height:1.55}.wrap{max-width:1180px;margin:0 auto;padding:36px 24px 72px}h1{font-size:34px;margin:0 0 8px}h2{margin-top:34px;border-bottom:1px solid var(--line);padding-bottom:8px}.lead{font-size:18px;color:var(--muted);max-width:900px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;margin:22px 0}.card{background:rgba(255,250,240,.86);border:1px solid var(--line);border-radius:18px;padding:18px;box-shadow:0 10px 25px #0000000d}.big{font-size:30px;font-weight:bold}.good{color:var(--good)}.bad{color:var(--bad)}table{border-collapse:collapse;width:100%;background:rgba(255,250,240,.92);border:1px solid var(--line);border-radius:16px;overflow:hidden}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:#efe2cd;font-size:13px;text-transform:uppercase;letter-spacing:.04em}tr:last-child td{border-bottom:0}.mono{font-family:Menlo,Consolas,monospace;font-size:12px}.note{background:#f1eadf;border-left:5px solid var(--accent);padding:14px 16px;border-radius:10px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.ex{background:#fffaf0;border:1px solid var(--line);border-radius:14px;padding:14px;margin:12px 0}.small{font-size:13px;color:var(--muted)}@media(max-width:850px){.grid{grid-template-columns:1fr}.wrap{padding:24px 14px}table{font-size:13px}}
'''

def esc(x): return html.escape(str(x))
job_tr=''.join(f"<tr><td class='mono'>{esc(r['job'])}</td><td>{esc(r['dataset'])}</td><td>{r['count']}</td><td>{r['base_correct']}/{r['count']} ({pct(r['baseline_acc'])})</td><td>{r['clean_correct']}/{r['count']} ({pct(r['clean_acc'])})</td><td class='{ 'good' if r['delta']>=0 else 'bad'}'>{pp(r['delta'])}</td><td>+{r['up']} / -{r['down']}</td><td>{r['orig_parent']}→{r['clean_parent']}</td><td>{r['orig_child']}→{r['clean_child']}</td></tr>" for r in rows)
ds_tr=''.join(f"<tr><td>{esc(ds)}</td><td>{v['count']}</td><td>{pct(v['baseline_acc'])}</td><td>{pct(v['clean_acc'])}</td><td class='{ 'good' if v['delta']>=0 else 'bad'}'>{pp(v['delta'])}</td></tr>" for ds,v in by_ds.items())

sample_html=[]
for job in JOBS:
    sample_html.append(f"<h3>{esc(job)}</h3>")
    for label,title in [('up','Baseline wrong → Clean correct'),('down','Baseline correct → Clean wrong')]:
        sample_html.append(f"<div class='small'>{title}</div>")
        for ex in flips[job][label][:2]:
            sample_html.append("<div class='ex'>")
            sample_html.append(f"<div class='mono'>{esc(ex['question_id'])}</div>")
            sample_html.append(f"<p><b>Q:</b> {esc(ex['question'][:420])}</p>")
            sample_html.append(f"<p><b>Gold:</b> {esc(ex['gold'])}</p>")
            sample_html.append(f"<p><b>Before:</b> {esc(ex['baseline_pred'][:300])}</p>")
            sample_html.append(f"<p><b>After:</b> {esc(ex['clean_pred'][:300])}</p>")
            mem=' | '.join(ex['clean_memory_sample'])[:500]
            sample_html.append(f"<p class='small'><b>Clean retrieved memory sample:</b> {esc(mem)}</p>")
            sample_html.append("</div>")
        if not flips[job][label]: sample_html.append("<p class='small'>None.</p>")

html_doc=f'''<!doctype html><html><head><meta charset="utf-8"><title>Opus Round2 Key-Clean Ablation</title><style>{style}</style></head><body><div class="wrap">
<h1>Opus Round2 Key-Clean Ablation</h1>
<p class="lead">测评对象：Opus 写入的 LoCoMo 前两个 conv、HaluMem 前两个 user、小说前两个 trace（trace1/trace3）。改动后重新走 dense retrieval + 4o answer + evaluator；对小说保持原实验的去选择项设置。</p>
<div class="cards"><div class="card"><div class="small">Overall micro</div><div class="big { 'good' if overall_micro['delta']>=0 else 'bad'}">{pp(overall_micro['delta'])}</div><div>{pct(overall_micro['baseline_acc'])} → {pct(overall_micro['clean_acc'])} · n={overall_micro['count']}</div></div><div class="card"><div class="small">Overall macro</div><div class="big { 'good' if overall_macro['delta']>=0 else 'bad'}">{pp(overall_macro['delta'])}</div><div>{pct(overall_macro['baseline_acc'])} → {pct(overall_macro['clean_acc'])}</div></div></div>
<h2>结论</h2>
<div class="note"><p><b>结论一句话：</b>在这个 6-trace 小测评集上，去掉 writer 生成的 <span class="mono">validity</span> 和 <span class="mono">kind</span>，同时把 <span class="mono">bucket_key</span> 压成单层、把 <span class="mono">fact_key</span> 改成两层，并没有伤害总体 QA；micro accuracy 从 {pct(overall_micro['baseline_acc'])} 到 {pct(overall_micro['clean_acc'])}，提升 {pp(overall_micro['delta'])}。</p><p>LoCoMo 和 HaluMem 都小幅提升，说明 answer/retrieval 更依赖自然语言事实本体、时间文本、bucket/fact key 的检索词，而不是 <span class="mono">validity/kind</span> 这两个标签。小说是唯一不稳定项：trace1 小涨、trace3 小跌；trace3 的下降主要来自中文/中英混合 key 被机械归一后改变了 dense 排名，且没有做实体同义合并。</p></div>
<h2>Dataset Aggregate</h2><table><tr><th>Dataset</th><th>Questions</th><th>Baseline Opus R2 + 4o</th><th>Key-clean + 4o</th><th>Delta</th></tr>{ds_tr}</table>
<h2>Per Job</h2><table><tr><th>Job</th><th>Dataset</th><th>Q</th><th>Baseline</th><th>Clean</th><th>Delta</th><th>Flips</th><th>Parents</th><th>Children</th></tr>{job_tr}</table>
<h2>具体改动</h2><ul><li>删除 child text 中的 <span class="mono">[validity=...]</span>：不再把 current/historical/pending 当 writer 强标签。</li><li>删除 child text 中的 <span class="mono">[kind=...]</span>：只内部用于推断 fact_key，不给 answer 模型。</li><li><span class="mono">bucket_key</span> 改成单层 atom：例如 <span class="mono">martin_mark.father</span> → <span class="mono">martin_mark_father</span>；当前版本不做 Paz=帕兹=玩家 这类实体注册表合并。</li><li><span class="mono">fact_key</span> 改成两层 <span class="mono">domain.slot</span>：例如 <span class="mono">martin_mark.gender</span> → <span class="mono">identity.gender</span>。</li><li><span class="mono">status</span> 保留：因为它表达 observed/asserted/reported/planned/hypothetical 这种来源/语气，不完全等价于 bucket。</li></ul>
<h2>样例 Flips</h2>{''.join(sample_html)}
<h2>产物路径</h2><ul><li>Clean snapshots: <span class="mono">{esc(SNAP)}</span></li><li>4o QA results: <span class="mono">{esc(NEW.parent)}</span></li><li>Machine-readable summary: <span class="mono">{esc(OUT/'key_clean_ablation_summary.json')}</span></li></ul>
</div></body></html>'''
(OUT/'index.html').write_text(html_doc, encoding='utf-8')
print(OUT/'index.html')
