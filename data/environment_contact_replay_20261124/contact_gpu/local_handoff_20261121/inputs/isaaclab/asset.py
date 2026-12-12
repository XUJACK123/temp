"""Create collision-only OpenUSD assets from compiled MuJoCo model data."""
import math

from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade


def orient(q):
    return Gf.Quatd(q[0], Gf.Vec3d(*q[1:]))


def float_quat(q):
    return Gf.Quatf(q.GetReal(), Gf.Vec3f(*q.GetImaginary()))


def pose(shape, xyz, quaternion):
    shape.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    shape.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(quaternion)


def material(stage, prim, path, friction):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")


def geom_prim(stage, path, geom):
    kind = geom["kind"]
    size = geom["size"]
    if kind == "box":
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(2.)
    elif kind == "sphere":
        shape = UsdGeom.Sphere.Define(stage, path)
        shape.CreateRadiusAttr(size[0])
    elif kind in ("cylinder", "capsule"):
        shape = (UsdGeom.Cylinder if kind == "cylinder" else UsdGeom.Capsule).Define(stage, path)
        shape.CreateRadiusAttr(size[0])
        shape.CreateHeightAttr(2 * size[1])
        shape.CreateAxisAttr("Z")
    elif kind == "mesh":
        shape = UsdGeom.Mesh.Define(stage, path)
        shape.CreateSubdivisionSchemeAttr("none")
        shape.CreatePointsAttr([Gf.Vec3f(*v) for v in geom["vertices"]])
        shape.CreateFaceVertexCountsAttr([3] * len(geom["faces"]))
        shape.CreateFaceVertexIndicesAttr([i for face in geom["faces"] for i in face])
        UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
    else:
        raise ValueError(f"Unsupported collider: {kind}")
    pose(shape, geom["pos"], orient(geom["quat"]))
    if kind == "box":
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    collision = PhysxSchema.PhysxCollisionAPI.Apply(shape.GetPrim())
    collision.CreateContactOffsetAttr(.001)
    collision.CreateRestOffsetAttr(0.)
    return shape.GetPrim()


def robot_asset(stage, root, model):
    UsdGeom.Xform.Define(stage, root)
    paths, positions, rotations, parents, local_rotations = {}, {}, {}, {}, {}
    for body in model["bodies"]:
        name, parent = body["name"], body["parent"]
        path = root + "/" + name
        link = UsdGeom.Xform.Define(stage, path)
        rotation = orient(body["quat"])
        local_rotations[name] = rotation
        local_position = Gf.Vec3d(*body["pos"])
        if parent is None:
            position = Gf.Vec3d(0.)
            UsdPhysics.ArticulationRootAPI.Apply(link.GetPrim())
            prop = PhysxSchema.PhysxArticulationAPI.Apply(link.GetPrim())
            prop.CreateEnabledSelfCollisionsAttr(False)
            prop.CreateSolverPositionIterationCountAttr(8)
            prop.CreateSolverVelocityIterationCountAttr(2)
        else:
            position = positions[parent] + rotations[parent].Transform(local_position)
            rotation = rotations[parent] * rotation
        paths[name], positions[name], rotations[name], parents[name] = path, position, rotation, parent
        pose(link, position, rotation)
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(link.GetPrim())
        mass.CreateMassAttr(body["mass"])
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*body["com"]))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*body["inertia"]))
        mass.CreatePrincipalAxesAttr(float_quat(orient(body["inertia_quat"])))
        for geom in body["geoms"]:
            child = path + "/" + geom["name"]
            collider = geom_prim(stage, child, geom)
            material(stage, collider, child + "/Material", geom["friction"][0])
    for spec in model["joints"]:
        child = spec["body"]
        parent = parents[child]
        if spec["axis"] != [0., 0., 1.] or spec["pos"] != [0., 0., 0.]:
            raise ValueError(f"Unexpected calibrated joint frame: {spec}")
        joint = UsdPhysics.RevoluteJoint.Define(stage, root + "/" + spec["name"])
        joint.CreateAxisAttr("Z")
        joint.CreateBody0Rel().SetTargets([Sdf.Path(paths[parent])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(paths[child])])
        offset = rotations[parent].GetInverse().Transform(positions[child] - positions[parent])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*offset))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
        joint.CreateLocalRot0Attr(float_quat(local_rotations[child]))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.))
        if spec["range"] is not None:
            lo, hi = map(math.degrees, spec["range"])
            joint.CreateLowerLimitAttr(lo)
            joint.CreateUpperLimitAttr(hi)
        api = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
        api.CreateArmatureAttr(spec["armature"])


