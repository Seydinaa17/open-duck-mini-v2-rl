from pathlib import Path
import mujoco

ROOT = Path(__file__).resolve().parent.parent
XML = (
    ROOT
    / "upstream/Open_Duck_Playground/playground/open_duck_mini_v2/xmls/scene_flat_terrain.xml"
)

m = mujoco.MjModel.from_xml_path(str(XML))
print("timestep:", m.opt.timestep)
print("nq:", m.nq, "| nv:", m.nv, "| nu:", m.nu, "| keyframes:", m.nkey)
print("joints:", [m.joint(i).name for i in range(m.njnt)])
print("actuators:", [m.actuator(i).name for i in range(m.nu)])
