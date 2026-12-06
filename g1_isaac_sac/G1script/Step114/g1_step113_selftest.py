import numpy as np
from g1_step113_hybrid import command,HORIZON
from g1_step113_dial import DialConfig,DIALOptimizer
for base in [np.array([.5,0.,0.]),np.array([.5,.45,-.9]),np.array([.5,-.25,.8])]:
    assert np.allclose(command(base,[0,0]),base,atol=1e-7)
    for c in [[1,1],[-1,-1],[10,-10]]:
        out=command(base,c)
        assert abs(out[0]-base[0])<1e-7
        assert np.all(np.abs(out[1:])<=np.maximum([.25,.8],np.abs(base[1:]))+1e-7)
        assert np.all(np.abs(out[1:]-base[1:])<=np.array([.15,.30])+1e-7)
opt=DIALOptimizer(2,DialConfig(samples=6,horizon_steps=HORIZON,knot_intervals=2,iterations=2,init_iterations=2,sigma=.6,freeze_first=False),seed=120)
target=np.array([-.4,.3]);score=lambda u:np.mean((u-target)**2,axis=(1,2))
r=opt.optimize(np.zeros((3,2)),score,selection='best_sample')
assert r.controls.shape==(11,2)
a=score(r.controls[None])[0];b=score(np.zeros((1,11,2)))[0]
assert a<b
print('PASS: command bounds and synthetic optimizer',a,b)

from g1_step113_hybrid import prediction_wrenches
x=np.arange(24,dtype=float).reshape(4,6)
for mode in ('observer','oracle_torso','oracle_distributed'):
    w=prediction_wrenches(mode,x,1,[2,3],4.)
    assert w.shape==(3,4,6)
    offset=np.zeros((4,6));offset[1,1]=4.
    assert np.array_equal(w[1]-w[0],offset) and np.array_equal(w[2]-w[0],-offset)
    if mode=='oracle_distributed':assert np.array_equal(w[0],x)
    elif mode=='oracle_torso':assert np.array_equal(w[0].sum(0),np.r_[x[:,:2].sum(0),np.zeros(4)])
    else:assert np.array_equal(w[0].sum(0),[2,3,0,0,0,0])
print('PASS: oracle wrench placement and matched uncertainty offsets')
