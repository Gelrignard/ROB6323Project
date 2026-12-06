"""Enable the original G1 leg collision proxies and measure lateral separation."""
import itertools

LEG_BODIES = {s: tuple(f'{s}_{n}_link' for n in ('hip_roll','knee','ankle_roll')) for s in ('left','right')}
LEG_GEOMS = {s: tuple(f'{s}_{n}' for n in ('thigh','shin','foot')) for s in LEG_BODIES}


def enable_leg_geoms(root):
    """Activate existing capsules/boxes, without editing mass, geometry or gains."""
    geoms = {g.get('name'): g for g in root.findall('./worldbody//geom')}
    contact = root.find('contact')
    if contact is None:
        import xml.etree.ElementTree as ET
        contact = ET.SubElement(root, 'contact')
    import xml.etree.ElementTree as ET
    for side in LEG_BODIES:
        for name in LEG_GEOMS[side]:
            if name not in geoms:
                raise ValueError(f'Missing original collision geom {name}')
            g = geoms[name]
            g.set('contype','1'); g.set('conaffinity','1')
            g.set('condim','3')
        # Suppress overlap of adjacent proxy volumes on the SAME limb only.
        for b1,b2 in itertools.combinations(LEG_BODIES[side],2):
            name=f'filter_{b1}_{b2}'
            if not any(e.get('name')==name for e in contact.findall('exclude')):
                ET.SubElement(contact,'exclude',name=name,body1=b1,body2=b2)
    return [n for side in LEG_GEOMS.values() for n in side]


def signed_lateral_separation(left, right, q):
    """Left minus right in the horizontal pelvis-heading frame, xyzw quaternion."""
    import torch
    x,y,z,w=q.unbind(-1)
    fx=1-2*(y*y+z*z); fy=2*(x*y+w*z)
    norm=(fx.square()+fy.square()).sqrt().clamp_min(1e-6)
    delta=left-right
    return (-fy*delta[...,0]+fx*delta[...,1])/norm


def leg_separations(env):
    robot=env.scene['robot']; d=robot.data
    def tensor(a): return a.torch if hasattr(a,'torch') else a
    p=tensor(d.body_link_pos_w); q=tensor(d.root_quat_w)
    names=robot.body_names
    def sep(suffix):
        return signed_lateral_separation(p[:,names.index('left_'+suffix+'_link')],p[:,names.index('right_'+suffix+'_link')],q)
    return sep('ankle_roll'),sep('knee')


def crossing_cost(feet, knees, minimum=.10):
    """Soft clearance target; negative signed separation indicates reversed ordering."""
    return (((minimum-feet).clamp_min(0)/minimum).square()+((minimum-knees).clamp_min(0)/minimum).square()).clamp_max(8.)


def leg_crossing_penalty(env):
    return crossing_cost(*leg_separations(env))
