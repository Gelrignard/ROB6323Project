"""Robot interface reconstructed from the public Playground G1 and team PDF."""
import json
import hashlib
from pathlib import Path

LEG_SUFFIXES = ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')
ARM_SUFFIXES = ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')
LEGS = tuple(f'{side}_{j}_joint' for side in ('left','right') for j in LEG_SUFFIXES)
WAIST = ('waist_yaw_joint','waist_roll_joint','waist_pitch_joint')
ARMS = tuple(f'{side}_{j}_joint' for side in ('left','right') for j in ARM_SUFFIXES)
ALL_JOINTS = LEGS + WAIST + ARMS
ACTIVE = LEGS + WAIST[1:]
HELD = (WAIST[0],) + ARMS
ASSET_DIR = Path(__file__).resolve().parent.parent / 'robot_assets'


def nominal_pose():
    # Playground knees-bent lower body; teammate's arms-down pose.
    pose = dict(zip(LEGS, (-.312,0,0,.669,-.363,0)*2))
    pose.update(zip(WAIST,(0,0,.073)))
    pose.update(zip(ARMS, (.2,.2,0,1.28,0,0,0,.2,-.2,0,1.28,0,0,0)))
    return pose


def validate_joints(names):
    if len(names) != 29 or set(names) != set(ALL_JOINTS):
        raise ValueError(f'Expected exactly 29 named G1 hinges; missing={set(ALL_JOINTS)-set(names)}, extra={set(names)-set(ALL_JOINTS)}')


def load_contract():
    path=ASSET_DIR/'manifest.json'
    if not path.is_file():
        raise FileNotFoundError('Run prepare_robot.py and convert_robot.py first; no stock G1 fallback is allowed.')
    data=json.loads(path.read_text())
    validate_joints(data['joints'])
    if data['active_joints'] != list(ACTIVE):
        raise ValueError('Unexpected active joint order')
    return data


def contract_id():
    data = load_contract()
    # The converter's file location can change without changing the source model.
    data.pop('usd_path', None)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def validate_checkpoint_contract(checkpoint):
    if checkpoint.get('robot_contract_sha256') != contract_id():
        raise ValueError('Checkpoint robot contract differs from the prepared robot; train a new policy.')
