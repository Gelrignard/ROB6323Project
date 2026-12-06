import xml.etree.ElementTree as ET
import torch
from g1_wind_sac_14.leg_collision import LEG_BODIES, LEG_GEOMS, enable_leg_geoms, signed_lateral_separation, crossing_cost


def test_original_geometry_enabled_and_same_limb_excluded():
    r=ET.Element('mujoco'); w=ET.SubElement(r,'worldbody')
    for side,names in LEG_BODIES.items():
        for body,geom in zip(names,LEG_GEOMS[side]):
            b=ET.SubElement(w,'body',name=body); ET.SubElement(b,'geom',name=geom,size='.04',contype='0',conaffinity='0')
    assert len(enable_leg_geoms(r))==6
    enable_leg_geoms(r)
    for g in w.findall('.//geom'):
        assert g.get('size')=='.04' and g.get('contype')==g.get('conaffinity')=='1'
    excludes=r.findall('./contact/exclude'); assert len(excludes)==6
    assert all(e.get('body1').split('_')[0]==e.get('body2').split('_')[0] for e in excludes)


def test_lateral_separation_heading_and_cost():
    q=torch.tensor([[0.,0.,0.,1.],[0.,0.,2**-.5,2**-.5]])
    left=torch.tensor([[0.,.1,0.],[-.1,0.,0.]])
    right=-left
    sep=signed_lateral_separation(left,right,q)
    assert torch.allclose(sep,torch.tensor([.2,.2]))
    assert torch.allclose(signed_lateral_separation(right,left,q),-sep)
    assert crossing_cost(sep,sep).max()==0
    assert crossing_cost(-sep,sep).min()>0
