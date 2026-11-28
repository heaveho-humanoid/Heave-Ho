import os
import isaaclab.sim as sim_utils
from isaaclab.assets.rigid_object import RigidObjectCfg

ASSET_PATH = os.path.dirname(__file__)

# Box carried by the robots: suitcase.usd is a 0.2 x 0.3 x 0.4 m box whose USD origin sits at a bottom corner.
# The task config sets the actual size (command.object_scale / randomization.body_scale) and mass.
SUITCASE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/suitcase",
    spawn=sim_utils.UsdFileCfg(
        scale=(3.5, 0.4667, 1.075),
        usd_path=f"{ASSET_PATH}/objects/suitcase/suitcase.usd",
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(
            mass=0.5,
        ),
    ),
)
