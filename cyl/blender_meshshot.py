"""Blender (workbench) renders of exported meshes, to inspect the actual printable geometry (holes, cages).
  blender -b -P blender_meshshot.py -- out_dir a.ply b.ply ...
Writes out_dir/<name>.png (transparent background, 3/4 view from slightly above)."""
import sys, os, math
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
out, files = argv[0], argv[1:]
os.makedirs(out, exist_ok=True)
sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "VERTEX"
sc.display.shading.show_cavity = True
sc.display.shading.cavity_type = "WORLD"
sc.display.shading.show_shadows = False
sc.render.film_transparent = True
sc.render.resolution_x = sc.render.resolution_y = int(os.environ.get("RES", 640))
cam_data = bpy.data.cameras.new("cam"); cam_data.type = "ORTHO"
cam = bpy.data.objects.new("cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam
el = math.radians(float(os.environ.get("ELEV", 18)))
for f in files:
    bpy.ops.wm.ply_import(filepath=f)
    ob = bpy.context.selected_objects[0]
    bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    lo = Vector([min(v[i] for v in bb) for i in range(3)]); hi = Vector([max(v[i] for v in bb) for i in range(3)])
    c = (lo + hi) / 2; size = max(hi.z - lo.z, hi.x - lo.x, hi.y - lo.y)
    d = 3 * size
    cam.location = c + Vector((d * math.cos(el) * 0.7071, -d * math.cos(el) * 0.7071, d * math.sin(el)))
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.ortho_scale = 1.15 * size
    sc.render.filepath = os.path.join(out, os.path.splitext(os.path.basename(f))[0] + ".png")
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(ob, do_unlink=True)
