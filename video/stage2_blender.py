"""Cycles renders for the README video: every predicted-vase step mesh + a turntable of the final mesh.
  blender -b -P video/stage2_blender.py -- <work_dir>
Writes <work_dir>/r_steps/sXX.png and <work_dir>/r_turn/tXX.png (RGBA, shadow catcher)."""
import sys, os, math, glob, bpy
from mathutils import Vector
work = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
sc.render.engine = "CYCLES"; sc.cycles.samples = int(os.environ.get("SAMPLES", 64)); sc.cycles.use_denoising = True
try:
    p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "CUDA"; p.get_devices()
    for d in p.devices: d.use = True
    sc.cycles.device = "GPU"
except Exception as e: print("cpu", e)
R = int(os.environ.get("RES", 720)); sc.render.resolution_x = sc.render.resolution_y = R
sc.render.film_transparent = True
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.35
bpy.ops.mesh.primitive_plane_add(size=1000); bpy.context.object.is_shadow_catcher = True
def light(name, loc, energy, size):
    L = bpy.data.lights.new(name, "AREA"); L.energy = energy; L.size = size
    o = bpy.data.objects.new(name, L); o.location = loc; sc.collection.objects.link(o)
    o.rotation_euler = (Vector((0, 0, 0.4)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
light("key", (-2.5, -3, 3.5), 520, 2.0); light("rim", (3, 2.5, 2.5), 300, 1.5); light("fill", (3.5, -2, 1), 90, 2.0)
mat = bpy.data.materials.new("glaze"); mat.use_nodes = True; nt = mat.node_tree; b = nt.nodes["Principled BSDF"]
b.inputs["Roughness"].default_value = 0.32
if "Coat Weight" in b.inputs: b.inputs["Coat Weight"].default_value = 0.35
attr = nt.nodes.new("ShaderNodeAttribute"); nt.links.new(attr.outputs["Color"], b.inputs["Base Color"])
cd = bpy.data.cameras.new("cam"); cd.lens = 70; cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam

def load(f):
    before = set(bpy.data.objects); bpy.ops.object.select_all(action="DESELECT"); bpy.ops.wm.ply_import(filepath=f)
    ob = [o for o in bpy.data.objects if o not in before][0]
    bpy.context.view_layer.objects.active = ob; ob.select_set(True); bpy.ops.object.shade_smooth()
    if ob.data.color_attributes: attr.attribute_name = ob.data.color_attributes[0].name
    ob.data.materials.clear(); ob.data.materials.append(mat)
    return ob

def bbox(ob):
    bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    return Vector([min(v[i] for v in bb) for i in range(3)]), Vector([max(v[i] for v in bb) for i in range(3)])

# frame everything on the final mesh so all steps share one camera
ref = load(f"{work}/final.ply"); lo, hi = bbox(ref)
H = hi.z - lo.z; Wd = max(hi.x - lo.x, hi.y - lo.y)
tgt = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z + H * 0.5)); el = math.radians(12)
dist = max(H, Wd) * 2.6
cam.location = tgt + Vector((0, -dist * math.cos(el), dist * math.sin(el)))
cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
for o in bpy.data.objects:
    if o.type == "MESH" and o is not ref and o.is_shadow_catcher: o.location.z = lo.z

os.makedirs(f"{work}/r_turn", exist_ok=True)
N = int(os.environ.get("TURN", 72)); piv = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, 0))
ref.location -= piv; tgt0 = ref.location.copy()
bpy.ops.object.select_all(action="DESELECT"); ref.select_set(True); bpy.context.view_layer.objects.active = ref
bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
for k in range(N):
    ref.rotation_euler = (0, 0, 2 * math.pi * k / N)
    sc.render.filepath = f"{work}/r_turn/t{k:02d}.png"; bpy.ops.render.render(write_still=True)
bpy.data.objects.remove(ref, do_unlink=True)

os.makedirs(f"{work}/r_steps", exist_ok=True)
for f in sorted(glob.glob(f"{work}/steps/s*.ply")):
    ob = load(f); ob.location.z += lo.z - bbox(ob)[0].z      # stand on the floor
    sc.render.filepath = f"{work}/r_steps/{os.path.basename(f)[:-4]}.png"; bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(ob, do_unlink=True)
