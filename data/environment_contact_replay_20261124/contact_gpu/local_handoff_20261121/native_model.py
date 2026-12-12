"""Native geometry shared by the training backend and field calibration."""
import xml.etree.ElementTree as ET

import mujoco


def numbers(values):
    return " ".join(str(x) for x in values)


def model_tree(spec):
    model = ET.Element("mujoco", model="calibrated_wheelleg")
    ET.SubElement(model, "compiler", angle="radian", autolimits="true")
    ET.SubElement(model, "option", timestep=str(spec["physics_dt_s"]), gravity="0 0 -9.81",
                  cone="elliptic", integrator="implicitfast", iterations="12", ls_iterations="6")
    world = ET.SubElement(model, "worldbody")
    floor_friction = float(spec["floor_friction"])
    ET.SubElement(world, "geom", name="floor", type="plane", size="1.4 1.4 .1",
                  pos=numbers((0, 0, spec["floor_z"])), contype="1", conaffinity="2",
                  friction=numbers((floor_friction, .005, .0001)))
    mapping = {}
    joints = {joint["body"]:joint for joint in spec["joints"]}
    for body in spec["bodies"]:
        parent = world if body["parent"] is None else mapping[body["parent"]]
        node = ET.SubElement(parent, "body", name=body["name"], pos=numbers(body["pos"]), quat=numbers(body["quat"]))
        mapping[body["name"]] = node
        ET.SubElement(node, "inertial", mass=str(body["mass"]), pos=numbers(body["com"]),
                      quat=numbers(body["inertia_quat"]), diaginertia=numbers(body["inertia"]))
        if body["parent"] is None:
            ET.SubElement(node, "freejoint", name="free_chassis")
        else:
            j = joints[body["name"]]
            joint = ET.SubElement(node, "joint", name=j["name"], axis=numbers(j["axis"]),
                                  pos=numbers(j["pos"]), armature=str(j["armature"]), margin="0",
                                  solreflimit=".008 1", frictionloss=str(j.get("static_friction_nm",0.)))
            if j["range"] is not None:
                joint.set("range", numbers(j["range"]))
        for k, geom in enumerate(body["geoms"]):
            kind = geom["kind"]
            if kind not in ("box", "sphere", "cylinder", "capsule", "ellipsoid"):
                raise ValueError(f"Unexpected collider in calibrated bundle: {kind}")
            length = {"box":3, "sphere":1, "cylinder":2, "capsule":2, "ellipsoid":3}[kind]
            ET.SubElement(node, "geom", name=f"{body['name']}_{k}", type=kind,
                          size=numbers(geom["size"][:length]), pos=numbers(geom["pos"]),
                          quat=numbers(geom["quat"]), contype="2", conaffinity="1",
                          friction=numbers(geom["friction"]), margin=".001", gap=".001",
                          solref=numbers(geom.get("contact_solref", [.008,1.])),
                          priority=str(geom.get("contact_priority",0)), solimp=".9 .99 .001")
    if spec.get("coupled_rotors"):
        tendons = ET.SubElement(model, "tendon")
        for rotor in spec["coupled_rotors"]:
            tendon = ET.SubElement(tendons, "fixed", name=rotor["name"], armature=str(rotor["armature"]))
            for joint, coefficient in rotor["transmission"]:
                ET.SubElement(tendon, "joint", joint=joint, coef=str(coefficient))
    return model


def build_model(spec):
    return mujoco.MjModel.from_xml_string(ET.tostring(model_tree(spec), encoding="unicode"))
