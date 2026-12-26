"""Offline audit. Run with python logDocs/audit_ncps.py. No model inference or file writes."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze_two_datasets import tokenize, fast_auroc, find_dev_thresholds

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def key(r):
    return r['vid'], r['qid']

def load(path, labels):
    rows = json.loads((path / 'predictions.json').read_text())
    idx = {key(r): r for r in rows}
    assert len(rows) == len(idx) == len(labels) == len(set(map(key, labels)))
    rows = [idx[key(l)] for l in labels]
    assert all(r['query'] == l['query'] and r['y'] == 1-l['no_answer']
               and (not r['y'] or r['gt'] == l['relevant_windows']) for r,l in zip(rows, labels))
    def col(k):
        return np.array([r[k] for r in rows], float)
    a,b = np.array([r['top1_span'] for r in rows]).T
    assert all(len(r['gt']) == 1 for r in rows if r['y'])
    c,d = np.array([(r['gt'] or [[0.,0.]])[0] for r in rows]).T
    u = np.maximum(0, np.minimum(b,d)-np.maximum(a,c))/np.maximum(1e-12,np.maximum(b,d)-np.minimum(a,c))
    np.testing.assert_allclose(u, col('top1_iou'), atol=1e-8)
    np.testing.assert_allclose(col('gp_logit'),col('g_logit')+col('p_logit'),atol=1e-6)
    return dict(y=col('y').astype(bool), iou=u, g=col('g_logit'), gp=col('gp_logit'),
                p=col('p_logit'), cov=col('top50_cov_05'), allcov=col('all_cand_cov_05'),
                nc=col('n_valid_cands'), ratio=(d-c)/col('duration'))

def metrics(x,head,sw,t=0):
    y,u,s = x['y'],x['iou'],x[head]
    a = s>=t
    v = np.where(y,a*u,~a)
    cols = [a==y,v>=.3,v>=.5,v>=.7,v]
    row = np.column_stack(cols).astype(float)
    z = (u==0)&y
    tn = ~y & ~a
    fpr = a[~y].mean()
    out = [*row.mean(0),tn.mean(),(a*u).mean(), fpr,a[y].mean(),
           (a[y] & (u[y]>=.5)).mean(),(a[y] & (u[y]>=.7)).mean(),
           u[y].mean(),z[y].mean(),(a&z)[y].mean(),(u[y]>=.5).mean(),(u[y]>=.7).mean(),
           x['cov'][y].mean(),x['allcov'][y].mean(),(x['nc'][y]<=50).mean(),
           sw[~y].mean(),a[sw].mean(),a[~y&~sw].mean(),(a&sw).mean(),
           fast_auroc(s,y), ((~a)*u).mean(), (v>0).mean(), x['cov'][a&z].mean()]
    return np.array(out)*100, row

def ceilings(x):
    # Test-only upper bounds. No threshold selection for deployment.
    s,y,u = x["gp"],x["y"],x["iou"]
    idx = np.argsort(s)
    valid = np.r_[True,np.diff(s[idx])>0,True]
    def best(value):
        gain = (~y).astype(float)-value
        return (value.sum()+np.r_[0.,np.cumsum(gain[idx])][valid].max())*100/len(s)
    return [best(y),best(u)]

def fmt(x):
    return " ".join(f"{v:.3f}" for v in x)

def audit(dataset,prefix,name,seeds):
    base = ROOT/'data'/dataset
    labels = {split:read(base/f'{name}_{split}_rf.jsonl') for split in ('dev','test')}
    print(dataset, "train rows", len(read(next(base.glob('*train*format.jsonl')))))
    lab = labels['test']
    last = list({r['qid']:i for i,r in enumerate(lab)}.values())
    print("all, qid, neg among last",len(lab),len(last),sum(lab[i]['no_answer'] for i in last))
    pos_tokens = {}
    for l in lab:
        if not l['no_answer']:
            pos_tokens.setdefault(l['vid'],set()).update(tokenize(l['query']))
    sw = np.array([l['no_answer'] and bool(tokenize(l['query'])&pos_tokens.get(l['vid'],set())) for l in lab])
    runs = ['b','m_lam002']
    if dataset=='charades':
        runs += ['allvalid_lam002']
    print("Acc R03 R05 R07 mIoU TN U_TP FPR TPR E05 E07 Pre_mIoU zero_pos accepted_zero_pos Pre05 Pre07 top50cov allcov <=50cand SWneg FPRsw FPRother FPsw/N AUC FN_iou R0+ cov_accepted_zero")
    scores,rows = {},{}
    for run in runs:
        for seed in seeds:
            dev,x = [load(ROOT/'work_dirs'/f'{prefix}_eval_{split}_{run}_s{seed}',labels[split]) for split in ('dev','test')]
            for head in ['g','gp']:
                k = run+'_'+head
                folder = ROOT/'work_dirs'/f'{prefix}_eval_dev_{run}_s{seed}'
                fm = json.loads((folder/'thresholds.json').read_text())['readouts'][head]['fold_mean']
                for mode,t in [('zero',0),('fm',fm),('devAcc',find_dev_thresholds(dev,head)['bestAcc'])]:
                    values,row = metrics(x,head,sw,t)
                    scores.setdefault((k,mode),[]).append(values)
                    rows.setdefault((k,mode),[]).append(row)
            if run == 'm_lam002':
                print(seed,"gp",fmt(scores[k,'zero'][-1][:5]),"oracle acc,miou",fmt(ceilings(x)))
                y = x['y']
                print("mean g+,p+,gp+,gp-",fmt([x[h][y].mean() for h in ('g','p','gp')]+[x['gp'][~y].mean()]))
                if dataset=='charades':
                    row_last = rows[k,"zero"][-1][last,1:].mean(0)*100
                    scores.setdefault((k,'last'),[]).append(row_last)
                    ordered = sorted(range(len(lab)),key=lambda i: (lab[i]['vid'],str(lab[i]['qid'])))
                    sorted_last = list({lab[i]['qid']:i for i in ordered}.values())
                    scores.setdefault((k,'sorted_last'),[]).append(rows[k,'zero'][-1][sorted_last,1:].mean(0)*100)
                    for desc,mask in [('accept_to_reject',(x['g']>=0)&(x['gp']<0)),('reject_to_accept',(x['g']<0)&(x['gp']>=0))]:
                        scores.setdefault((k,desc+'_pos_neg_hit05'),[]).append(np.array([(mask&y).sum(),(mask&~y).sum(),(mask&(x['iou']>=.5)).sum()]))
                    for t in [-.3,-.15,.1,.2]:
                        scores.setdefault((k,str(t)),[]).append(metrics(x,head,sw,t)[0][:5])
                    for lo,hi in [(0,.2),(.2,.4),(.4,1.01)]:
                        sel = y & (x['ratio']>=lo) & (x['ratio']<hi)
                        u=x['iou'][sel]
                        print("gt ratio",lo,hi,sel.sum(),"zero%, count, Pre05%",fmt([(u==0).mean()*100,(u==0).sum(),(u>=.5).mean()*100]))
    for (k,mode),v in scores.items():
        print(k,mode,fmt(np.mean(v,axis=0)[:None if mode=='zero' else 11]))
    if dataset=='charades':
        # Fixed seeds, paired per-video resampling. Preserve the observed row weights within each sampled video.
        group = np.unique([l['vid'] for l in lab],return_inverse=True)[1]
        n = np.bincount(group)
        m = 'm_lam002_gp'
        for ref,mode in [('b_g','zero'),('b_gp','zero'),('m_lam002_g','zero'),('allvalid_lam002_gp','zero'),('b_g','fm')]:
            diff = np.subtract(rows[m,mode],rows[ref,mode])*100
            print("delta vs",ref,mode,"by seed",diff.mean(1).round(3))
            sums = np.column_stack([np.bincount(group,weights=c) for c in diff.mean(0).T])
            rng = np.random.default_rng(42)
            boot = []
            for _ in range(100):
                draw = rng.integers(len(n),size=(100,len(n)))
                boot.extend(sums[draw].sum(1)/n[draw].sum(1)[:,None])
            print("mean",fmt(diff.mean((0,1))),"CI95",np.percentile(boot,[2.5,97.5],axis=0).round(3))

def trace_overlap():
    # Trace has source videos but no query ID. Bound token overlap by considering
    # every annotated query on the source video as a possible training query.
    queries = {}
    for r in read(ROOT/"data/charades/charades_sta_train_sub.jsonl"):
        queries.setdefault(r["vid"],[]).append(tokenize(r["query"]))
    vocab = {v:set.union(*q) for v,q in queries.items()}
    for branch in ("shift","hard"):
        total = lo = hi = single = hits = 0
        for seed in (42,100,2026):
            with (ROOT/f"work_dirs/formal_m_lam002_s{seed}/neg_trace.jsonl").open() as f:
                for line in f:
                    m = json.loads(line)["neg_meta"]
                    for src,dst,valid in zip(m["pos_vids"],m[branch+"_vids"],m[branch+"_valid"]):
                        if valid:
                            flags = [not q.isdisjoint(vocab[dst]) for q in queries[src]]
                            total += 1
                            lo += all(flags)
                            hi += any(flags)
                            if len(flags)==1:
                                single += 1
                                hits += flags[0]
        print(branch,total,"overlap bounds %",fmt([100*lo/total,100*hi/total]),"single-query sources",single,"overlap %",100*hits/single)

if __name__ == '__main__':
    audit('charades','formal','charades_sta',[42,100,2026])
    audit('activitynet','anet','activitynet',[42,100])
    trace_overlap()
