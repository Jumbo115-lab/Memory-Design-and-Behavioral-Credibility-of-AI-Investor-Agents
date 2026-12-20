# 檢定力模擬
import importlib.util, sys, numpy as np, pandas as pd, statsmodels.formula.api as smf
spec=importlib.util.spec_from_file_location('m','/mnt/project-files/code/memory_experiment.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
paths=[v[1] for v in m.test_paths().values()]
gains=[np.array([1.0 if x>100 else (0.0 if x<100 else np.nan) for x in p[1:60]]) for p in paths]
def sim(n, beta, gamma, rng):
    rows=[]
    ai=0
    for persona in range(5):
        for a in range(n):
            ai+=1
            c = 0.005 if persona==0 else rng.uniform(0.03,0.10)
            for arm in (0,1):
                for g in gains:
                    for d,gn in enumerate(g):
                        if np.isnan(gn): continue
                        h = c + gn*(beta+gamma*arm)
                        s = rng.random()<max(h,0)
                        rows.append((ai,arm,gn,int(s)))
                        if s: break
    df=pd.DataFrame(rows,columns=['ai','arm','gain','sell'])
    r=smf.ols('sell~gain*arm+C(ai)',df).fit(cov_type='cluster',cov_kwds={'groups':df.ai})
    return r.pvalues['gain:arm']<0.05, len(df), df.sell.sum()
rng=np.random.default_rng(1)
R=int(sys.argv[1])
for n in (4,6,8,10):
    for gamma in (0.02,0.03,0.05):
        out=[sim(n,0.0,gamma,rng) for _ in range(R)]
        print(n,gamma,round(np.mean([o[0] for o in out]),2),int(np.mean([o[1] for o in out])),int(np.mean([o[2] for o in out])),flush=True)
