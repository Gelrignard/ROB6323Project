"""Retrieve the public MJX-era Playground robot, resolve meshes, record compiled parameters.
Run on a networked machine with git and the mujoco Python package.
"""
import argparse, hashlib, json, shutil, subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
from g1_wind_sac_14.robot_contract import ASSET_DIR, ACTIVE, HELD, validate_joints, nominal_pose


def git(*args):
    return subprocess.check_output(['git', *map(str,args)], text=True).strip()


def checkout(path, url, ref=None):
    if not path.exists():
        cmd=['clone','--depth','1']
        if ref: cmd += ['--branch',ref]
        git(*cmd,url,path)
    return git('-C',path,'rev-parse','HEAD')



def adapt_scene_contacts(root):
    """Remove external floor references while retaining foot collision geometry.

    Playground disables automatic contacts and uses explicit geom pairs.
    For robot-only import, enable each foot against a standard ground plane.
    Do not alter joint, actuator, inertia or other geometry parameters.
    """
    geoms = {g.get('name'): g for g in root.findall('./worldbody//geom') if g.get('name')}
    removed = []
    for contact in root.findall('contact'):
        for pair in list(contact.findall('pair')):
            names = (pair.get('geom1'), pair.get('geom2'))
            if 'floor' in names and 'floor' not in geoms:
                foot = names[1] if names[0] == 'floor' else names[0]
                if foot not in ('left_foot', 'right_foot') or foot not in geoms:
                    raise ValueError(f'Unexpected external floor pair: {names}')
                geom = geoms[foot]
                # Make both masks explicitly nonzero for cross-import compatibility.
                # Leg proxy activation is handled separately below.
                geom.set('contype', '1')
                geom.set('conaffinity', '1')
                geom.set('condim', pair.get('condim', '3'))
                # MJCF geom friction is sliding, torsional, rolling; pair friction
                # instead begins with two tangential coefficients.
                friction = pair.get('friction')
                if friction:
                    geom.set('friction', friction.split()[0] + ' 0.005 0.0001')
                removed.append(pair.get('name', f'{foot}_floor'))
                contact.remove(pair)
        if not len(contact):
            root.remove(contact)
    return removed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--playground',type=Path,default=ASSET_DIR/'upstream_playground')
    p.add_argument('--menagerie',type=Path,default=ASSET_DIR/'upstream_menagerie')
    p.add_argument('--xml',type=Path,help='Optional explicit robot-only Playground XML (not a scene).')
    a=p.parse_args(); ASSET_DIR.mkdir(exist_ok=True)
    pg=checkout(a.playground,'https://github.com/google-deepmind/mujoco_playground.git','v0.2.0') if a.xml is None else None
    mg=checkout(a.menagerie,'https://github.com/google-deepmind/mujoco_menagerie.git')
    src=a.xml or a.playground/'mujoco_playground/_src/locomotion/g1/xmls/g1_mjx_feetonly.xml'
    tree=ET.parse(src); root=tree.getroot()
    if root.findall('include'):
        raise ValueError('Use the standalone robot XML, not a scene with includes.')
    dest=ASSET_DIR/'meshes'; dest.mkdir(exist_ok=True)
    hashes={}
    for mesh in root.findall('./asset/mesh'):
        name=Path(mesh.attrib['file']).name
        original=a.menagerie/'unitree_g1/assets'/name
        if not original.is_file():
            original=src.parent/mesh.attrib['file']
        if not original.is_file(): raise FileNotFoundError(original)
        shutil.copyfile(original,dest/name)
        hashes[name]=hashlib.sha256((dest/name).read_bytes()).hexdigest()
        mesh.set('file',f'meshes/{name}')
    compiler=root.find('compiler')
    if compiler is not None:
        compiler.attrib.pop('meshdir',None); compiler.attrib.pop('assetdir',None)
    removed_floor_pairs = adapt_scene_contacts(root)
    print(f"Removed external floor contact pairs: {removed_floor_pairs}")
    from g1_wind_sac_14.leg_collision import enable_leg_geoms
    active_colliders = enable_leg_geoms(root)
    print("Enabled leg colliders:", active_colliders)
    # No world floor is added; Isaac Lab owns the terrain.
    xml=ASSET_DIR/'g1.xml'; tree.write(xml,encoding='utf-8',xml_declaration=True)
    import mujoco
    model=mujoco.MjModel.from_xml_path(str(xml))
    joint_names=[model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    validate_joints(joint_names)
    if model.nq != 36 or model.nv != 35 or model.nu != 29: raise ValueError('Expected floating base + 29 hinges and 29 servos')
    pose=nominal_pose(); joints={}
    for name in joint_names:
        j=model.joint(name).id; d=int(model.jnt_dofadr[j]);
        acts=[i for i in range(model.nu) if model.actuator_trnid[i,0]==j and model.actuator_trntype[i]==mujoco.mjtTrn.mjTRN_JOINT]
        if len(acts)!=1: raise ValueError(f'{name}: expected one joint position servo')
        i=acts[0]; kp=float(model.actuator_gainprm[i,0]); kv=-float(model.actuator_biasprm[i,2]); gear=float(model.actuator_gear[i,0])
        if kp<=0 or abs(float(model.actuator_biasprm[i,1])+kp)>1e-6 or abs(gear-1)>1e-6: raise ValueError(f'{name}: unsupported servo')
        lo,hi=map(float,model.jnt_range[j]); flo,fhi=map(float,model.jnt_actfrcrange[j]);
        if not model.jnt_actfrclimited[j] or not flo<0<fhi: raise ValueError(f'{name}: missing torque limits')
        if not lo <= pose[name] <= hi: raise ValueError(f'{name}: nominal angle outside range')
        limit=min(-flo,fhi)
        if model.actuator_forcelimited[i]: limit=min(limit,*map(abs,model.actuator_forcerange[i]))
        joints[name]=dict(range=[lo,hi],torque_limit=limit,kp=kp,kv=kv,passive_damping=float(model.dof_damping[d]),armature=float(model.dof_armature[d]),friction=float(model.dof_frictionloss[d]))
    manifest=dict(leg_collision_revision=1,active_leg_colliders=active_colliders,removed_scene_contact_pairs=removed_floor_pairs,source='MuJoCo Playground public robot; reconstructed, not verified against teammate commit',playground_commit=pg,menagerie_commit=mg,source_xml_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),local_xml_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),mesh_sha256=hashes,mujoco_version=mujoco.__version__,mass_kg=float(model.body_mass.sum()),joints=joints,active_joints=list(ACTIVE),held_joints=list(HELD),nominal_pose=pose,physics_dt=.002,control_dt=.02)
    (ASSET_DIR/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Compiled {len(joints)} hinges, {model.nu} servos, {manifest["mass_kg"]:.3f} kg. 14 policy actions. Next: convert_robot.py')

if __name__=='__main__': main()
