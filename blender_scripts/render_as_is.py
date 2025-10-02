import bpy, sys, os, argparse, math
from mathutils import Vector
from math import radians


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--fov", type=float, default=35.0, help="camera FOV degrees")
    p.add_argument("--azimuth-angles", type=float, nargs="+", default=[0])
    p.add_argument("--elevation-angles", type=float, nargs="+", default=[0])
    p.add_argument("--distance-scale", type=float, default=3.0)
    p.add_argument("--transparent", action="store_true")
    return p.parse_args(argv)


def clean_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_gltf(path):
    bpy.ops.import_scene.gltf(filepath=path)


def scene_bounds():
    minv = Vector((1e9, 1e9, 1e9))
    maxv = Vector((-1e9, -1e9, -1e9))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        return Vector((0, 0, 0)), 1.0
    for o in meshes:
        for v in o.bound_box:
            w = o.matrix_world @ Vector(v)
            minv.x, minv.y, minv.z = min(minv.x, w.x), min(minv.y, w.y), min(minv.z, w.z)
            maxv.x, maxv.y, maxv.z = max(maxv.x, w.x), max(maxv.y, w.y), max(maxv.z, w.z)
    center = (minv + maxv) * 0.5
    size = (maxv - minv)
    radius = max(size.x, size.y, size.z) * 0.5
    return center, max(radius, 1e-4)


def ensure_camera():
    cam = bpy.data.objects.get("RenderCam")
    if not cam:
        cam_data = bpy.data.cameras.new("RenderCam")
        cam = bpy.data.objects.new("RenderCam", cam_data)
        bpy.context.scene.collection.objects.link(cam)
    cam.data.clip_start = 0.001
    cam.data.clip_end = 10000.0
    return cam


def look_at(obj, target):
    direction = (target - obj.location).normalized()
    quat = direction.to_track_quat('-Z', 'Y')
    obj.rotation_euler = quat.to_euler()


def place_camera(center, radius, az_deg, el_deg, dist_scale, fov_deg):
    cam = ensure_camera()
    az = radians(az_deg)
    el = radians(el_deg)
    dist = radius * float(dist_scale) * 1.2
    x = center.x + dist * math.cos(el) * math.cos(az)
    y = center.y + dist * math.cos(el) * math.sin(az)
    z = center.z + dist * math.sin(el)
    cam.location = Vector((x, y, z))
    look_at(cam, center)
    cam.data.angle = radians(fov_deg)
    bpy.context.scene.camera = cam
    return cam


def configure_render(res, transparent=False):
    scn = bpy.context.scene

    # Pick a supported engine for this Blender version
    try:
        available = {item.identifier for item in scn.render.bl_rna.properties['engine'].enum_items}
    except Exception:
        available = set()

    for eng in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT', 'CYCLES', 'BLENDER_WORKBENCH'):
        if not available or eng in available:
            try:
                scn.render.engine = eng
                break
            except Exception:
                continue

    scn.render.resolution_x = res
    scn.render.resolution_y = res
    scn.render.resolution_percentage = 100
    scn.render.film_transparent = bool(transparent)
    img = scn.render.image_settings
    img.file_format = 'PNG'
    img.color_mode = 'RGBA' if transparent else 'RGB'
    img.color_depth = '8'
    img.compression = 0


def ensure_world_ambient(strength=1.0, color=(0.8, 0.8, 0.8, 1.0)):
    scn = bpy.context.scene
    world = scn.world
    if not world:
        world = bpy.data.worlds.new("World")
        scn.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    bg = nodes.get("Background")
    if not bg:
        bg = nodes.new(type="ShaderNodeBackground")
        out = nodes.get("World Output") or nodes.new(type="ShaderNodeOutputWorld")
        world.node_tree.links.new(bg.outputs[0], out.inputs[0])
    bg.inputs[0].default_value = color
    bg.inputs[1].default_value = float(strength)


def _light_objects():
    return [o for o in bpy.context.scene.objects if o.type == 'LIGHT']


def ensure_key_light(center, radius, energy=5.0):
    if _light_objects():
        return
    light_data = bpy.data.lights.new(name="KeySun", type='SUN')
    light_data.energy = float(energy)
    light_obj = bpy.data.objects.new(name="KeySun", object_data=light_data)
    bpy.context.scene.collection.objects.link(light_obj)
    # Position at an angle above the object
    dist = radius * 6.0
    light_obj.location = Vector((center.x + dist, center.y - dist, center.z + dist))
    look_at(light_obj, center)


def render_png(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def main():
    args = parse_args()
    clean_scene()
    import_gltf(args.model)
    center, radius = scene_bounds()
    os.makedirs(args.output, exist_ok=True)
    configure_render(args.res, transparent=args.transparent)
    # Ensure some light so models using original materials are visible
    ensure_world_ambient(strength=0.8, color=(0.8, 0.8, 0.8, 1.0))
    ensure_key_light(center, radius, energy=3.0)

    # Broadcast elevation if single value provided
    elevs = args.elevation_angles
    if len(elevs) == 1 and len(args.azimuth_angles) > 1:
        elevs = [elevs[0]] * len(args.azimuth_angles)

    for idx, (az, el) in enumerate(zip(args.azimuth_angles, elevs)):
        place_camera(center, radius, az, el, args.distance_scale, args.fov)
        suffix = f"a{int(az):03d}_e{int(el):+03d}"
        out_path = os.path.join(args.output, f"render_{suffix}.png")
        render_png(out_path)


if __name__ == "__main__":
    main()


