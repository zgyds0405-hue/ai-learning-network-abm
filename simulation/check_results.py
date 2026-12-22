"""Repeat the original runs. No model changes. The hook reads the traces returned by the original solver."""
from pathlib import Path
import numpy as np
import csv,sys
import reproduce_paper_sim as core
import exp5_pioneer_small_world as exp5
import counterintuitive_experiments as ci
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'check'
OUT.mkdir(exist_ok=True)
compute=core.run_sim_sparse

def pioneer():
    rows=[]
    def monitor(*a,**kw):
        r=compute(*a,**kw)
        count=(r['u_hist']>=.30).sum(1)
        hits=np.flatnonzero(count>=r['u_hist'].shape[1]*.50)
        hit=bool(len(hits))
        M=len(count)-1
        rows.append([int(hits[0]) if hit else '', min(hits[0],M) if hit else M, int(not hit),int(hit and hits[0]==M),int(count[100]),int(count[-1])])
        return r
    exp5.run_sim_sparse=monitor
    exp5.save_all_formats=lambda *a,**kw:None
    exp5.run_exp5_pioneer_diffusion(str(OUT),n_trials=10,seed=7001)
    name='exp5_pioneer_small_world_summary.csv'
    assert (ROOT/'extended_results'/name).read_text(encoding='utf-8-sig')==(OUT/name).read_text(encoding='utf-8-sig')
    assert len(rows)==70
    with (OUT/'T50_runs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['p','重复','构网种子','决策种子','首次达标轮次','截尾轮次','截至第200轮未达标','恰在第200轮首次达标','第100轮采纳人数','第200轮采纳人数'])
        rng=np.random.default_rng(7001)
        data=list(csv.reader((ROOT/'extended_results'/name).open(encoding='utf-8-sig')))[1:]
        for j,entry in enumerate(data):
            batch=rows[j*10:j*10+10]
            for k,r in enumerate(batch):
                seed=int(rng.integers(0,10**9));w.writerow([entry[0],k+1,seed,seed+99]+r)
            assert np.isclose(np.mean([r[1] for r in batch]),float(entry[5]))
            print(entry[0],[r[0] for r in batch],'missing',sum(r[2] for r in batch),'exactly M',sum(r[3] for r in batch))
    print('EXP5 VERIFIED')

def panels():
    records=[]
    class HaveData(Exception):pass
    def monitor(*a,**kw):
        r=compute(*a,**kw)
        records.append(r)
        if len(records)==100: raise HaveData
        return r
    core.run_sim_sparse=monitor
    core.save_all_formats=lambda *a,**kw:None
    try:core.generate_paper_figures(str(OUT))
    except HaveData: pass
    assert len(records)==100
    name='paper_table5_summary.csv'
    assert (ROOT/'paper_results'/name).read_text(encoding='utf-8-sig')==(OUT/name).read_text(encoding='utf-8-sig')
    data={}
    for lab,a in [('f2',records[:40]),('f3',records[40:])]:
        for name in ['u_mean','u_var','h1_mean','h2_mean','P_mean','u_final']:
            y=np.array([r[name] for r in a]).reshape(10,len(a)//10,-1).transpose(1,0,2)
            data[lab+'_'+name]=y
            if name!='u_final': print(lab,name,y.mean(axis=1)[:,-1])
    np.savez_compressed(OUT/'traces.npz',**data)
    p=data['f2_P_mean'].mean(axis=1)
    print('S2-S1,S3-S2,S4-S3',np.diff(p[:,-1]),p[3,5]-p[2,5],p[2,74]-p[1,74])
    t=ci.make_paired_sw(1600,8,.15,10,8201)
    print('Mentor counts',[int(np.sum(np.random.default_rng(a[0]+5).random(1600)<.25)) for a in t])
    print('PANELS VERIFIED')

if __name__=='__main__':
    if 'pioneer' in sys.argv or len(sys.argv)==1:pioneer()
    if 'panels' in sys.argv or len(sys.argv)==1:panels()
