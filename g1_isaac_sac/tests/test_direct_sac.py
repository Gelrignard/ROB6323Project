import torch
from g1_wind_sac_14.sac import SACAgent,SACConfig,ReplayBuffer
from g1_wind_sac_14.locomotion import locomotion_success,shaped_reward


def test_direct_actor_bounded_and_no_teacher():
    a=SACAgent(336,14,'cpu',SACConfig(history_len=4)); obs=torch.randn(8,336)
    assert not hasattr(a.actor,'teacher')
    assert all('teacher' not in k for k in a.state_dict()['actor'])
    for deterministic in (True,False):
        y=a.act(obs,deterministic=deterministic)
        assert y.shape==(8,14) and torch.isfinite(y).all() and (y.abs()<=1).all()


def test_sac_update_and_round_trip():
    a=SACAgent(24,14,'cpu',SACConfig(history_len=4)); b=ReplayBuffer(64,24,14,torch.device('cpu'))
    obs=torch.randn(32,24); b.add(obs,a.act(obs),torch.randn(32),torch.randn_like(obs),torch.zeros(32))
    before=[p.detach().clone() for p in a.actor.parameters()]; result=a.update(b.sample(16))
    assert all(torch.isfinite(torch.tensor(v)) for v in result.values())
    assert any(not torch.equal(p,q) for p,q in zip(a.actor.parameters(),before))
    c=SACAgent(24,14,'cpu',SACConfig(history_len=4)); c.load_state_dict(a.state_dict())
    assert torch.equal(a.act(obs,deterministic=True),c.act(obs,deterministic=True))


def test_gate_rejects_standing_crouching_falls_and_poor_tracking():
    fall=torch.tensor([0,0,0,1,0],dtype=torch.bool); timeout=~fall
    n=torch.full((5,),100.)
    result=locomotion_success(fall,timeout,n,torch.tensor([50.,0.,50.,50.,50.]),torch.tensor([1.,25.,1.,1.,20.]),torch.tensor([72.,72.,50.,72.,72.]),.5)
    assert result.tolist()==[True,False,False,False,False]
    r=shaped_reward(torch.zeros(2),torch.tensor([.72,.52]),.02,.5,.72)
    assert r[0]==0 and torch.isclose(r[1],torch.tensor(-.01))
