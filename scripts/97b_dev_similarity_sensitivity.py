"""Development-set sensitivity to train-similar contexts (LRE Section 4.4). No training.
Repeats the character 3-5-gram TF-IDF screen of scripts/97_post_review_analyses.py, removes
development contexts with similarity >= 0.45 to any training context, and rescores the final
encoder (runs/ablations/H1_DROP10_S45_ABLATION_full). Usage: python scripts/97b_dev_similarity_sensitivity.py <repo_root>"""
import json,sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.metrics import f1_score
B=sys.argv[1].rstrip('/')+'/'
L=lambda p:[json.loads(x) for x in open(B+p,encoding='utf-8') if x.strip()]
train=L('data/primary/train.jsonl'); dg=L('data/evaluation/preview_v0.1/dev_general.jsonl'); ds=L('data/evaluation/preview_v0.1/dev_stress.jsonl'); gold=L('data/evaluation/gold_v1.0/gold/TR-FactBench_controlled480_GOLD_v1.0.jsonl')
ctx=lambda rows:list(dict.fromkeys(r['context'] for r in rows))
C={'train':ctx(train),'dev_general':ctx(dg),'dev_stress':ctx(ds),'heldout':ctx(gold)}
vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),lowercase=True,sublinear_tf=True); vec.fit(sum(C.values(),[]))
X={k:vec.transform(v) for k,v in C.items()}
LABS=['supported','partially_supported','contradicted','unverifiable']
for name,rows,pf in [('dev_general',dg,'predictions_DEV960-GEN.jsonl'),('dev_stress',ds,'predictions_DEV600-STR.jsonl')]:
    m=linear_kernel(X[name],X['train']).max(axis=1); flag={c for c,s in zip(C[name],m) if s>=.45}
    print(name,len(C[name]),'n>=.45',len(flag),'max',round(float(m.max()),3))
    P={r['example_id']:r for r in L('runs/ablations/H1_DROP10_S45_ABLATION_full/'+pf)}
    idk='example_id' if 'example_id' in rows[0] else None
    g=[r['gold_label'] for r in rows]; p=[P[r[idk]]['predicted_label'] for r in rows]
    mism=sum(P[r[idk]]['gold_label']!=r['gold_label'] for r in rows)
    keep=[i for i,r in enumerate(rows) if r['context'] not in flag]
    f_all=f1_score(g,p,labels=LABS,average='macro'); f_keep=f1_score([g[i] for i in keep],[p[i] for i in keep],labels=LABS,average='macro')
    fl=[i for i in range(len(rows)) if i not in set(keep)]
    acc_fl=np.mean([g[i]==p[i] for i in fl]); acc_keep=np.mean([g[i]==p[i] for i in keep])
    print(' gold mismatch pred-file vs dev',mism,'| all',round(f_all,3),'| without flagged',round(f_keep,3),'n',len(keep),'| flagged n',len(fl),'acc flagged',round(acc_fl,3),'acc rest',round(acc_keep,3))
