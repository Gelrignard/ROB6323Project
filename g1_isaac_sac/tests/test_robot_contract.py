import pytest
from g1_wind_sac_14.robot_contract import ALL_JOINTS, ACTIVE, HELD, nominal_pose, validate_joints


def test_joint_partition():
    assert len(ALL_JOINTS)==29 and len(set(ALL_JOINTS))==29
    assert len(ACTIVE)==14 and len(HELD)==15
    assert not set(ACTIVE)&set(HELD)
    assert set(ACTIVE)|set(HELD)==set(ALL_JOINTS)
    assert ACTIVE[-2:]==('waist_roll_joint','waist_pitch_joint')
    validate_joints(ALL_JOINTS)
    with pytest.raises(ValueError): validate_joints(ACTIVE)


def test_nominal_pose():
    pose=nominal_pose()
    assert set(pose)==set(ALL_JOINTS)
    assert pose['left_shoulder_roll_joint']==-pose['right_shoulder_roll_joint']==.2
    assert pose['left_elbow_joint']==pose['right_elbow_joint']==1.28
    assert pose['waist_yaw_joint']==0
