"""Inspect composed USD and author explicit same-leg exclusions."""
from itertools import combinations
from .leg_collision import LEG_BODIES


def get_leg_shapes(stage):
    from pxr import Usd, UsdPhysics
    result={n:[] for side in LEG_BODIES.values() for n in side}
    for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI): continue
        body=p
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI): body=body.GetParent()
        if not body or body.GetName() not in result: continue
        # Original leg proxies are capsules and foot boxes, not visual meshes.
        expected='Cube' if body.GetName().endswith('ankle_roll_link') else 'Capsule'
        if p.GetTypeName()==expected: result[body.GetName()].append(p)
    for name, shapes in result.items():
        if len(shapes)!=1: raise RuntimeError(f'{name}: expected one original primitive collider, got {[str(p.GetPath()) for p in shapes]}')
    return {k:v[0] for k,v in result.items()}


def configure_usd_leg_collision(path):
    from pxr import Usd, UsdPhysics, Sdf
    stage=Usd.Stage.Open(str(path)); shapes=get_leg_shapes(stage)
    for p in shapes.values():
        if p.IsInstanceProxy(): raise RuntimeError(f'Cannot edit instance proxy {p.GetPath()}')
        UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(True)
    roots=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if not roots: raise RuntimeError('No articulation root found')
    for p in roots:
        # Native Newton and legacy importer attributes; runtime check is authoritative.
        for name in ('newton:selfCollisionEnabled','physxArticulation:enabledSelfCollisions'):
            p.CreateAttribute(name,Sdf.ValueTypeNames.Bool).Set(True)
    for side in LEG_BODIES.values():
        for a,b in combinations(side,2):
            UsdPhysics.FilteredPairsAPI.Apply(shapes[a]).CreateFilteredPairsRel().AddTarget(shapes[b].GetPath())
    stage.GetRootLayer().Save()
    print('Enabled six original leg collision primitives and same-leg proxy exclusions.')
