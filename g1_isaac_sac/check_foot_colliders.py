"""Check the composed converted USD for enabled collision shapes on both ankle-roll links.
This is a USD structural check, not a Newton runtime contact test.
"""
import json
from pathlib import Path
from pxr import Usd, UsdPhysics, UsdGeom

assets = Path(__file__).resolve().parent / 'robot_assets'
manifest = json.loads((assets / 'manifest.json').read_text())
path = assets / manifest['usd_path']
stage = Usd.Stage.Open(str(path))
if not stage:
    raise RuntimeError(f'Cannot open {path}')
print(f'USD: {path}; metersPerUnit={UsdGeom.GetStageMetersPerUnit(stage)}')
feet = {'left': [], 'right': []}
for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
    if not prim.HasAPI(UsdPhysics.CollisionAPI):
        continue
    enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    print(f'{prim.GetPath()} type={prim.GetTypeName()} enabled={enabled}')
    for side in feet:
        if f'{side}_ankle_roll_link' in str(prim.GetPath()) and enabled is not False:
            feet[side].append(str(prim.GetPath()))
for side, paths in feet.items():
    print(f'{side} foot: {len(paths)} enabled collider(s)')
if not all(feet.values()):
    raise SystemExit('FAIL: no enabled collision API found under one or both ankle-roll links. Do not train.')
print('PASS: both feet have authored USD collision shapes. Verify actual Newton contacts in a short rollout before training.')
