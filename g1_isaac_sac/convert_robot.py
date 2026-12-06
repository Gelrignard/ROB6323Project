"""Convert the prepared MJCF to USD using the Isaac Lab 3.0 importer."""
import argparse, json
from pathlib import Path
from g1_wind_sac_14.robot_contract import ASSET_DIR, load_contract
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg
from isaaclab.utils.version import standalone_importers_available

p=argparse.ArgumentParser(description=__doc__)
add_launcher_args(p)
a=p.parse_args(); a.require_kit=not standalone_importers_available()
a.physics='isaacsim_physx' if a.require_kit else 'newton_mjwarp'
manifest=load_contract()
from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg
with launch_simulation(cfg=PhysicsCfg(), launcher_args=a):
    converter=MjcfConverter(MjcfConverterCfg(asset_path=str(ASSET_DIR/'g1.xml'),usd_dir=str(ASSET_DIR/'usd'),force_usd_conversion=True,merge_mesh=False,collision_from_visuals=False,self_collision=True,import_physics_scene=False))
    path=Path(converter.usd_path).resolve()
    if not path.is_file(): raise FileNotFoundError(path)
    from g1_wind_sac_14.usd_leg_collision import configure_usd_leg_collision
    configure_usd_leg_collision(path)
    manifest['usd_path']=str(path.relative_to(ASSET_DIR.resolve()))
    (ASSET_DIR/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Generated:',path)
