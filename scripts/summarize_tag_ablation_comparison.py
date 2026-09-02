import json, html
from pathlib import Path
from datetime import datetime
ROOT=Path('/Users/anitaleungxx/Desktop/story_add')
JOBS=['locomo_conv1','locomo_conv2','halumem_user0','halumem_user1','story_trace1','story_trace3']
DS={'locomo_conv1':'LoCoMo','locomo_conv2':'LoCoMo','halumem_user0':'HaluMem','halumem_user1':'HaluMem','story_trace1':'Novel','story_trace3':'Novel'}
CONFIGS={
 'opus_baseline': ROOT/'outputs/opus_writer_2x2/final_round2/refine_v2_coverage_chain/{job}/memory_only/claude-opus-4-7/{job}',
 'opus_key_status': ROOT/'outputs/opus_round2_key_clean_ablation/qa_4o/claude-opus-4-7-keyclean-v1/{job}',
 'opus_no_kvs': ROOT/'outputs/opus_round2_no_kvs_ablation/qa_4o/claude-opus-4-7-no-kvs-v1/{job}',
 '4o_baseline': ROOT/'outputs/write_refinement_dense/round2_flat_coverage_chain/refine_v2_coverage_chain/{job}/memory_only/gpt-4o-mini/{job}',
 '4o_key_status': ROOT/'outputs/gpt4o_round2_key_clean_ablation/qa_4o/gpt-4o-mini-keyclean-v1/{job}',
 '4o_no_kvs': ROOT/'outputs/gpt4o_round2_no_kvs_ablation/qa_4o/gpt-4o-mini-no-kvs-v1/{job}',
}
LABELS={
 'opus_baseline':'Opus R2 original', 'opus_key_status':'Opus key-clean keep status', 'opus_no_kvs':'Opus key-clean drop K/S/V',
 '4o_baseline':'4o R2 original', '4o_key_status':'4o key-clean keep status', '4o_no_kvs':'4o key-clean drop K/S/V'
}
def load_summary(run):
 p=run/'score_summary_answerhistory.json'
 return json.load(open(p,encoding='utf-8'))
def run_path(tpl,job): return Path(str(tpl).format(job=job))
def pct(x): return f'{100*x:.1f}%'
def pp(x): return f'{100*x:+.1f} pp'
rows=[]
for job in JOBS:
 rec={'job':job,'dataset':DS[job]}
 for key,tpl in CONFIGS.items():
  s=load_summary(run_path(tpl,job)); rec[key]=s['llm_accuracy']; rec[key+'_count']=s['count']; rec[key+'_correct']=round(s['llm_accuracy']*s['count'])
 rows.append(rec)

def agg(keys, jobs):
 out={}
 count=sum(next(r[k+'_count'] for r in rows if r['job']==j) for j in jobs for k in [keys[0]])
 for k in keys:
  total=sum(next(r[k] for r in rows if r['job']==j)*next(r[k+'_count'] for r in rows if r['job']==j) for j in jobs)
  out[k]=total/count
 out['count']=count
 return out
aggs={ds:agg(list(CONFIGS),[j for j in JOBS if DS[j]==ds]) for ds in ['LoCoMo','HaluMem','Novel']}
aggs['Overall micro']=agg(list(CONFIGS),JOBS)
macro={k:sum(r[k] for r in rows)/len(rows) for k in CONFIGS}; macro['count']='6 jobs'; aggs['Overall macro']=macro
report={'generated_at':datetime.now().isoformat(timespec='seconds'), 'jobs':rows, 'aggregates':aggs, 'labels':LABELS}
out=ROOT/'outputs/round2_tag_ablation_comparison.json'
out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def esc(x): return html.escape(str(x))
style='''body{margin:0;background:#f6f1e7;color:#1e211d;font-family:Georgia,"Times New Roman",serif}.wrap{max-width:1220px;margin:auto;padding:34px 22px 70px}h1{margin:0 0 10px;font-size:34px}h2{margin-top:32px;border-bottom:1px solid #d8cdb9;padding-bottom:8px}.lead{color:#696457;font-size:18px;max-width:950px}.note{background:#fff9ed;border:1px solid #d8cdb9;border-left:5px solid #315b72;border-radius:14px;padding:14px 18px;margin:18px 0}table{width:100%;border-collapse:collapse;background:#fffaf0;border:1px solid #d8cdb9}th,td{padding:9px 10px;border-bottom:1px solid #d8cdb9;text-align:left}th{background:#ecdfc9}.mono{font-family:Menlo,Consolas,monospace;font-size:12px}.good{color:#08794d;font-weight:bold}.bad{color:#b23a32;font-weight:bold}.small{color:#696457;font-size:13px}'''
# aggregate table
cols=list(CONFIGS)
head=''.join(f'<th>{esc(LABELS[c])}</th>' for c in cols)+ '<th>Opus noKSV Δ</th><th>4o noKSV Δ</th>'
agg_tr=[]
for name,a in aggs.items():
 vals=''.join(f'<td>{pct(a[c])}</td>' for c in cols)
 od=a['opus_no_kvs']-a['opus_baseline']; gd=a['4o_no_kvs']-a['4o_baseline']
 agg_tr.append(f"<tr><td>{esc(name)}</td><td>{a['count']}</td>{vals}<td class='{ 'good' if od>=0 else 'bad'}'>{pp(od)}</td><td class='{ 'good' if gd>=0 else 'bad'}'>{pp(gd)}</td></tr>")
job_tr=[]
for r in rows:
 vals=''.join(f"<td>{r[c+'_correct']}/{r[c+'_count']} ({pct(r[c])})</td>" for c in cols)
 od=r['opus_no_kvs']-r['opus_baseline']; gd=r['4o_no_kvs']-r['4o_baseline']
 job_tr.append(f"<tr><td class='mono'>{esc(r['job'])}</td><td>{r['dataset']}</td>{vals}<td class='{ 'good' if od>=0 else 'bad'}'>{pp(od)}</td><td class='{ 'good' if gd>=0 else 'bad'}'>{pp(gd)}</td></tr>")
html_doc=f'''<!doctype html><html><head><meta charset="utf-8"><title>Round2 Tag Ablation Comparison</title><style>{style}</style></head><body><div class="wrap">
<h1>Round2 Tag Ablation: kind/status/validity</h1>
<p class="lead">同一 6-job 小测评集，answer 全部用 4o-mini。比较原始 Round2、key-clean 保留 status、key-clean 且删除 kind/status/validity 三种形态，在 Opus writer 和 4o writer 下的分数。</p>
<div class="note"><b>一句话结论：</b>删除三类 tag 后，Opus writer 仍然总体小涨，4o writer 总体小跌。也就是说 Opus 的有效信息更多在自然语言 memory text 里；4o 的写入更依赖 tag/key 里残留的检索词，尤其 LoCoMo 和 HaluMem user0 比较敏感。</div>
<h2>Aggregate</h2><table><tr><th>Scope</th><th>Count</th>{head}</tr>{''.join(agg_tr)}</table>
<h2>Per Job</h2><table><tr><th>Job</th><th>Dataset</th>{head}</tr>{''.join(job_tr)}</table>
<h2>Interpretation</h2><ul><li>Opus noKSV micro: {pct(aggs['Overall micro']['opus_baseline'])} → {pct(aggs['Overall micro']['opus_no_kvs'])} ({pp(aggs['Overall micro']['opus_no_kvs']-aggs['Overall micro']['opus_baseline'])})。</li><li>4o noKSV micro: {pct(aggs['Overall micro']['4o_baseline'])} → {pct(aggs['Overall micro']['4o_no_kvs'])} ({pp(aggs['Overall micro']['4o_no_kvs']-aggs['Overall micro']['4o_baseline'])})。</li><li>和“保留 status”的 key-clean 相比，删除 status 对 Opus 影响很小，说明 status 不是主要收益来源。</li><li>对 4o writer，删除 status 后没有明显修复 key-clean 的总体下降；问题更可能来自 fact_key/bucket_key 规整删掉或改写了原始检索词，而不是 status 本身。</li></ul>
<h2>Paths</h2><ul><li><span class="mono">/Users/anitaleungxx/Desktop/story_add/outputs/opus_round2_no_kvs_ablation</span></li><li><span class="mono">/Users/anitaleungxx/Desktop/story_add/outputs/gpt4o_round2_no_kvs_ablation</span></li><li><span class="mono">/Users/anitaleungxx/Desktop/story_add/outputs/round2_tag_ablation_comparison.json</span></li></ul>
</div></body></html>'''
html_path=ROOT/'outputs/round2_tag_ablation_comparison.html'
html_path.write_text(html_doc,encoding='utf-8')
print(html_path)
