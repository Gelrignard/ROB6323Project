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
