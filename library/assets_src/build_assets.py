# SPDX-FileCopyrightText: 2026 David Martín Fortea
# SPDX-License-Identifier: Apache-2.0
"""Builds the visual meshes (glTF binary) and thumbnails of the library models with Blender.

  blender -b --python library/assets_src/build_assets.py -- [--only name1,name2] [--no-thumbs]

For every model of generate_library.py's catalogue it writes
  library/assets/<model>/visual.glb      PBR materials, embedded textures, Z up (Gazebo convention)
  library/assets/<model>/thumbnail.png   512 x 512 render (Gazebo Fuel thumbnail)
Run generate_library.py afterwards: it copies them into models/ and keeps simple primitives
as collisions. Dimensions come from the same catalogue, so the visuals match the collisions
and the occupancy map.
"""
import math
import os
import random
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, LIB)
import generate_library as G  # noqa: E402
import textures as TX         # noqa: E402

TEXDIR = tempfile.mkdtemp(prefix="library_tex_")
_MATS = {}


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
def _save_image(name, arr, srgb, jpeg=None):
    h, w = arr.shape[:2]
    rgb = np.repeat(arr[..., None], 3, axis=-1) if arr.ndim == 2 else arr
    rgba = np.concatenate([rgb, np.ones((h, w, 1), np.float32)], axis=-1)
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(np.clip(rgba, 0, 1).astype(np.float32).ravel())
    jpeg = srgb if jpeg is None else jpeg
    ext = "jpg" if jpeg else "png"
    path = os.path.join(TEXDIR, f"{name}.{ext}")
    img.filepath_raw = path
    img.file_format = "JPEG" if jpeg else "PNG"
    if jpeg:
        bpy.context.scene.render.image_settings.quality = 90
    img.save()
    bpy.data.images.remove(img)
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    return img


def mat(key, kind, color=None, uv_m=1.0, emissive=False, two_sided=False, use_normal=True, **kw):
    """Principled BSDF material from a procedural texture. uv_m = size of one texture tile (m)."""
    if key in _MATS:
        return _MATS[key]
    fn = getattr(TX, kind)
    t = fn(color, **kw) if color is not None else fn(**kw)
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    # values are designed as linear colours (like the SDF diffuse colours): store them as sRGB
    alb = _save_image(f"{key}_albedo", np.clip(t["albedo"], 0, 1) ** (1 / 2.2), True)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = alb
    nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    r = t["roughness"]
    orm = np.stack([np.ones_like(r), r, np.full_like(r, t.get("metallic", 0.0))], axis=-1)
    t2 = nt.nodes.new("ShaderNodeTexImage")
    t2.image = _save_image(f"{key}_orm", orm, False, jpeg=True)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t2.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], b.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], b.inputs["Metallic"])
    if use_normal and t.get("normal_strength", 0) > 0:
        t3 = nt.nodes.new("ShaderNodeTexImage")
        t3.image = _save_image(f"{key}_normal", TX.normal_from_height(t["height"], t["normal_strength"]), False)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(t3.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    if emissive or t.get("emissive"):
        nt.links.new(tex.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = 1.0
    if "alpha" in t:
        b.inputs["Alpha"].default_value = t["alpha"]
        m.surface_render_method = "BLENDED"
    m.use_backface_culling = not two_sided
    m["uv_m"] = uv_m
    _MATS[key] = m
    return m


def _hex(c):
    return "".join(f"{int(round(v * 255)):02x}" for v in c)


def mat_for_color(c):
    """Material for a palette colour of generate_library.py."""
    c = tuple(c)
    if c in (G.WALL,):
        return mat(f"plaster_{_hex(c)}", "plaster", c, uv_m=2.0)
    if c == G.CEILING:
        return mat(f"plaster_{_hex(c)}", "plaster", c, uv_m=2.0)
    if c == G.FLOOR:
        return mat("floor_planks", "planks", c, uv_m=2.0)
    if c in (G.SKIRT, G.WOOD_DARK, G.WOOD_MED, G.WOOD_LIGHT):
        return mat(f"wood_{_hex(c)}", "wood", c, uv_m=1.0)
    if c == G.METAL:
        return mat("brushed_steel", "brushed_metal", c, uv_m=0.5)
    if c == G.BLACK:
        return mat("black_metal", "painted", c, uv_m=0.5, rough=0.45)
    if c in (G.WHITE, G.GREY):
        return mat(f"painted_{_hex(c)}", "painted", c, uv_m=0.5, rough=0.45)
    if c in (G.FAB_BLUE, G.FAB_GREEN, G.FAB_RED, G.FAB_GREY):
        return mat(f"fabric_{_hex(c)}", "fabric", c, uv_m=0.5)
    if c in (G.LEAF, G.LEAF2):
        return mat(f"foliage_{_hex(c)}", "foliage", c, uv_m=1.0)
    if c == G.POT:
        return mat("terracotta", "terracotta", c, uv_m=0.5)
    if c == G.GLASS:
        return mat("glass", "glass", c, two_sided=True)
    if c in (G.CARPET_BLUE, G.CARPET_RED):
        return mat(f"carpet_{_hex(c)}", "carpet", c, uv_m=1.0)
    if c == G.SCREEN:
        return mat("screen", "screen", uv_m=1.0)
    if c == G.PAVING:
        return mat("paving", "paving", c, uv_m=2.0)
    if c == G.BARK:
        return mat("bark", "bark", c, uv_m=1.0)
    if c == G.LAMP_LIGHT:
        return mat("lamp_light", "painted", c, emissive=True)
    return mat(f"painted_{_hex(c)}", "painted", c, uv_m=0.5, rough=0.4)


def M(name):
    """Named materials used by the dedicated builders."""
    table = {
        "oak": lambda: mat_for_color(G.WOOD_LIGHT),
        "walnut": lambda: mat_for_color(G.WOOD_DARK),
        "teak": lambda: mat_for_color(G.WOOD_MED),
        "steel": lambda: mat_for_color(G.METAL),
        "black_metal": lambda: mat_for_color(G.BLACK),
        "black_plastic": lambda: mat("black_plastic", "plastic", (0.05, 0.05, 0.055), uv_m=0.5, rough=0.5),
        "dark_fabric": lambda: mat("fabric_dark", "fabric", (0.09, 0.09, 0.1), uv_m=0.4),
        "white": lambda: mat_for_color(G.WHITE),
        "grey": lambda: mat_for_color(G.GREY),
        "aluminium": lambda: mat("aluminium", "brushed_metal", (0.8, 0.81, 0.83), uv_m=0.4),
        "brass": lambda: mat("brass", "brushed_metal", (0.78, 0.6, 0.3), uv_m=0.3),
        "green_glass": lambda: mat("green_shade", "plastic", (0.05, 0.32, 0.12), uv_m=0.3, rough=0.15),
        "warm_light": lambda: mat("warm_light", "painted", (1.0, 0.9, 0.7), emissive=True),
        "glass": lambda: mat_for_color(G.GLASS),
        "screen": lambda: mat_for_color(G.SCREEN),
        "keyboard": lambda: mat("keyboard", "keyboard", uv_m=1.0),
        "paper": lambda: mat("paper", "paper", uv_m=0.25),
        "soil": lambda: mat("soil", "soil", uv_m=0.3),
        "terracotta": lambda: mat_for_color(G.POT),
        "bark": lambda: mat_for_color(G.BARK),
        "rubber": lambda: mat("rubber", "plastic", (0.03, 0.03, 0.03), uv_m=0.2, rough=0.9),
        "magazines": lambda: mat("magazines", "magazine_covers", uv_m=1.0),
        "red_plastic": lambda: mat("red_plastic", "plastic", (0.6, 0.06, 0.05), rough=0.3),
        "blue_plastic": lambda: mat("blue_plastic", "plastic", (0.05, 0.15, 0.6), rough=0.3),
    }
    return table[name]()


# --------------------------------------------------------------------------
# Geometry helpers. Every part is a separate object (one material); they are
# joined into a single mesh at the end of each model.
# --------------------------------------------------------------------------
def _link(bm, material, name="part", sharp_deg=35.0, smooth=True):
    for f in bm.faces:
        f.smooth = smooth
    lim = math.radians(sharp_deg)
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > lim:
            e.smooth = False
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(material)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _uv_box(bm, uvm):
    """Box projection in metres. The texture u axis follows the longer in-plane axis of the part,
    so the wood grain runs along boards and legs."""
    uv = bm.loops.layers.uv.verify()
    if not bm.verts:
        return
    lo = [min(v.co[k] for v in bm.verts) for k in range(3)]
    hi = [max(v.co[k] for v in bm.verts) for k in range(3)]
    ext = [hi[k] - lo[k] for k in range(3)]
    for f in bm.faces:
        n = f.normal
        ax = max(range(3), key=lambda k: abs(n[k]))
        a, b = [k for k in range(3) if k != ax]
        if ext[b] > ext[a]:
            a, b = b, a
        for loop in f.loops:
            co = loop.vert.co
            loop[uv].uv = ((co[a] - lo[a]) / uvm, (co[b] - lo[b]) / uvm)


def _uv_cyl(bm, uvm, radius):
    """Cylindrical projection (u around, v up); near-horizontal faces get a planar projection."""
    uv = bm.loops.layers.uv.verify()
    circ = 2 * math.pi * max(radius, 1e-3)
    for f in bm.faces:
        if abs(f.normal.z) > 0.7:
            for loop in f.loops:
                loop[uv].uv = (loop.vert.co.x / uvm, loop.vert.co.y / uvm)
            continue
        us = [((math.atan2(l.vert.co.y, l.vert.co.x) / (2 * math.pi)) % 1.0) * circ / uvm for l in f.loops]
        if max(us) - min(us) > 0.5 * circ / uvm:
            us = [u + circ / uvm if u < 0.5 * circ / uvm else u for u in us]
        for loop, u in zip(f.loops, us):
            loop[uv].uv = (u, loop.vert.co.z / uvm)


def _place(bm, loc=(0, 0, 0), yaw=0.0, pitch=0.0, roll=0.0):
    R = (Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(pitch, 4, "Y") @ Matrix.Rotation(roll, 4, "X"))
    bmesh.ops.transform(bm, matrix=Matrix.Translation(Vector(loc)) @ R, verts=bm.verts)


def rbox(size, material, loc=(0, 0, 0), yaw=0.0, pitch=0.0, roll=0.0, bevel=None, segs=2,
         taper=None, shear=None, bend=None, cuts=0, name="box"):
    """Box with rounded (bevelled) edges.
    taper=(fx, fy): scale of the bottom face; shear=(dx, dy): offset of the top face;
    bend=b: bends the box along x by b metres in -y at the ends (needs cuts)."""
    sx, sy, sz = size
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    if cuts:
        xe = [e for e in bm.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > 0.5]
        bmesh.ops.subdivide_edges(bm, edges=xe, cuts=cuts, use_grid_fill=True)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    b = min(0.005, 0.2 * min(size)) if bevel is None else min(bevel, 0.45 * min(size))
    if b > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=b, offset_type="OFFSET", segments=segs,
                        profile=0.5, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _uv_box(bm, material.get("uv_m", 1.0))
    for v in bm.verts:
        t = (v.co.z + sz / 2) / sz                    # 0 bottom .. 1 top
        if taper:
            v.co.x *= taper[0] + (1 - taper[0]) * t
            v.co.y *= taper[1] + (1 - taper[1]) * t
        if shear:
            v.co.x += shear[0] * t
            v.co.y += shear[1] * t
        if bend:
            v.co.y -= bend * (2 * v.co.x / sx) ** 2
    _place(bm, loc, yaw, pitch, roll)
    return _link(bm, material, name)


def cushion(size, material, loc=(0, 0, 0), yaw=0.0, pitch=0.0, softness=0.35, name="cushion"):
    """Upholstered cushion: a box with large, soft rounded edges and a slight crown on top."""
    sx, sy, sz = size
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=softness * min(size), offset_type="OFFSET",
                    segments=5, profile=0.5, affect="EDGES", clamp_overlap=True)
    for v in bm.verts:                                 # crown: the middle bulges a little
        if v.co.z > 0:
            v.co.z += 0.12 * sz * (1 - (2 * v.co.x / sx) ** 2) * (1 - (2 * v.co.y / sy) ** 2)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _uv_box(bm, material.get("uv_m", 0.5))
    _place(bm, loc, yaw, pitch)
    return _link(bm, material, name, sharp_deg=80.0)


def lathe(profile, material, loc=(0, 0, 0), segs=32, name="lathe", sharp_deg=40.0, rot=(0.0, 0.0, 0.0)):
    """Solid of revolution around z. profile: [(r, z), ...] from bottom to top; start and end
    with r = 0 to close the solid."""
    bm = bmesh.new()
    verts = [bm.verts.new((max(r, 0.0), 0.0, z)) for r, z in profile]
    edges = [bm.edges.new((a, b)) for a, b in zip(verts, verts[1:])]
    bmesh.ops.spin(bm, geom=verts + edges, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi,
                   steps=segs, use_merge=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _uv_cyl(bm, material.get("uv_m", 0.5), max(r for r, _ in profile))
    _place(bm, loc, *rot)
    return _link(bm, material, name, sharp_deg=sharp_deg)


def cylinder(r, h, material, loc=(0, 0, 0), bevel=0.003, segs=32, name="cyl"):
    b = min(bevel, r * 0.3, h * 0.3)
    prof = [(0, 0), (r - b, 0), (r, b), (r, h - b), (r - b, h), (0, h)]
    x, y, z = loc
    return lathe(prof, material, (x, y, z - h / 2), segs, name)


def wheel(r, w, material, loc, yaw=0.0, segs=24):
    """Wheel / disc whose axle is horizontal (along the local y axis, turned by yaw)."""
    b = min(0.004, r * 0.2, w * 0.3)
    prof = [(0, -w / 2), (r - b, -w / 2), (r, -w / 2 + b), (r, w / 2 - b), (r - b, w / 2), (0, w / 2)]
    return lathe(prof, material, loc, segs, "wheel", rot=(yaw, 0.0, math.pi / 2))


def tube(points, radius, material, segs=12, name="tube"):
    """Tube along a polyline (use many points for curves)."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = max(1, segs // 4 - 1)
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for p, co in zip(sp.points, points):
        p.co = (co[0], co[1], co[2], 1.0)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    _uv_box(bm, material.get("uv_m", 0.5))
    return _link(bm, material, name, sharp_deg=60.0)


SIGNATURE = "GH: Davilood"


def _inter():
    """Inter, the font that ships with Blender (SIL Open Font License 1.1). Named explicitly so that the
    credit in the README stays right: Blender's <builtin> 3D text font is a different one."""
    if "Inter" not in bpy.data.fonts:
        path = os.path.join(bpy.utils.system_resource("DATAFILES"), "fonts", "Inter.woff2")
        bpy.data.fonts.load(path).name = "Inter"
    return bpy.data.fonts["Inter"]


def text(body, size, material, loc, yaw=0.0, name="text"):
    """Flat text, facing -y before yaw (yaw = pi makes it face +y). Centred on loc."""
    cu = bpy.data.curves.new(name, "FONT")
    cu.font = _inter()
    cu.body = body
    cu.size = size
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.resolution_u = 4
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    for f in bm.faces:                       # font faces point +z; make sure none is flipped
        if f.normal.z < 0:
            f.normal_flip()
    _uv_box(bm, 1.0)
    _place(bm, loc, yaw, 0.0, math.pi / 2)
    return _link(bm, material, name, smooth=False)


def signed_screen(width, height, loc, yaw):
    """Monitor wallpaper with the author's signature."""
    rbox((width, 0.004, height), mat("screen_wallpaper", "screen", (0.04, 0.09, 0.2), windows=0),
         loc, yaw, bevel=0.0)
    off = 0.0025
    x, y, z = loc
    # the screen box faces +y for yaw 0: put the text just in front of it
    tx, ty = x - off * math.sin(yaw), y + off * math.cos(yaw)
    text(SIGNATURE, height * 0.17, mat("screen_text", "painted", (0.75, 0.92, 1.0), emissive=True),
         (tx, ty, z), yaw + math.pi)


def arc(center, radius, a0, a1, n=16, plane="xz"):
    cx, cy, cz = center
    pts = []
    for k in range(n + 1):
        a = a0 + (a1 - a0) * k / n
        if plane == "xz":
            pts.append((cx + radius * math.cos(a), cy, cz + radius * math.sin(a)))
        elif plane == "yz":
            pts.append((cx, cy + radius * math.cos(a), cz + radius * math.sin(a)))
        else:
            pts.append((cx + radius * math.cos(a), cy + radius * math.sin(a), cz))
    return pts


def blob(radius, material, loc, seed=0, squash=1.0, rough=0.18, subdiv=3, name="blob"):
    """Irregular sphere (tree crowns, shrubs)."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius)
    waves = [(Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))).normalized(),
              rnd.uniform(2, 5), rnd.uniform(0, 6.28)) for _ in range(6)]
    for v in bm.verts:
        d = v.co.normalized()
        k = sum(math.sin(f * d.dot(w) * 3.0 + ph) for w, f, ph in waves) / len(waves)
        v.co = d * radius * (1 + rough * k)
        v.co.z *= squash
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for loop in f.loops:
            d = loop.vert.co.normalized()
            loop[uv].uv = (math.atan2(d.y, d.x) / math.pi * radius * 2, d.z * radius * 2)
    _place(bm, loc)
    return _link(bm, material, name, sharp_deg=90.0)


def leaf(length, width, material, base, yaw, tilt, droop=0.25, name="leaf"):
    """A two-sided leaf: pointed ellipse, folded along the midrib and drooping at the tip."""
    nu, nv = 8, 2
    bm = bmesh.new()
    uv = bm.loops.layers.uv.verify()
    for side, dz in ((1, 0.0), (-1, -0.0015)):          # two sheets: visible from both sides
        grid = []
        for i in range(nu + 1):
            u = i / nu
            w = width / 2 * (math.sin(math.pi * u) ** 0.8)
            row = []
            for j in range(-nv, nv + 1):
                v = j / nv
                row.append(bm.verts.new((u * length, v * w, -droop * length * u * u + abs(v) * w * 0.35 + dz)))
            grid.append(row)
        for i in range(nu):
            for j in range(2 * nv):
                q = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]
                f = bm.faces.new(q if side > 0 else q[::-1])
                for loop in f.loops:
                    co = loop.vert.co
                    loop[uv].uv = (co.x / length, 0.5 + co.y / max(width, 1e-3))
    _place(bm, base, yaw, -tilt)
    return _link(bm, material, name, sharp_deg=90.0)


# --------------------------------------------------------------------------
# Generic builder: the visual primitives of the model, rounded and textured
# --------------------------------------------------------------------------
def build_generic(m, skip=None):
    for p in m.preview:
        if skip and skip(p):
            continue
        if p[0] == "box":
            _, x, y, z, sx, sy, sz, yaw, c = p
            rbox((sx, sy, sz), mat_for_color(c), (x, y, z), yaw, bevel=min(0.006, 0.25 * min(sx, sy, sz)))
        elif p[0] == "cyl":
            _, x, y, z, r, h, c = p
            cylinder(r, h, mat_for_color(c), (x, y, z))
        else:
            _, x, y, z, r, c = p
            blob(r, mat_for_color(c), (x, y, z), seed=int(1000 * (x + y + z)) % 997, rough=0.12)


# --------------------------------------------------------------------------
# Books
# --------------------------------------------------------------------------
def build_books(books, spine_dir_fn=None, designs=8):
    """One mesh per book colour. The spine (the face towards the reader) shows a spine design,
    the top shows the page edges, the sides the plain cover."""
    by_col = {}
    for i, b in enumerate(books):
        by_col.setdefault(b[7], []).append((i, b))
    paper = M("paper")
    for col, group in by_col.items():
        cover = mat(f"book_{col}", "book_spines", G.BOOK_COLORS[col], uv_m=1.0, use_normal=False,
                    n=256, seed=31 + col)
        bm = bmesh.new()
        uv = bm.loops.layers.uv.verify()
        for i, (x, y, z, sx, sy, sz, yaw, _) in group:
            rnd = random.Random(i * 7919 + col)
            d = rnd.randrange(designs)
            out = spine_dir_fn(x, y) if spine_dir_fn else (1 if y >= 0 else -1)
            c, s = math.cos(yaw), math.sin(yaw)
            vs = []
            for dz in (-1, 1):
                for dy in (-1, 1):
                    for dx in (-1, 1):
                        lx, ly = dx * sx / 2, dy * sy / 2
                        vs.append(bm.verts.new((x + lx * c - ly * s, y + lx * s + ly * c, z + dz * sz / 2)))

            def V(dx, dy, dz):
                return vs[dz * 4 + dy * 2 + dx]
            faces = {
                "+x": (V(1, 0, 0), V(1, 1, 0), V(1, 1, 1), V(1, 0, 1)),
                "-x": (V(0, 0, 0), V(0, 0, 1), V(0, 1, 1), V(0, 1, 0)),
                "+y": (V(0, 1, 0), V(0, 1, 1), V(1, 1, 1), V(1, 1, 0)),
                "-y": (V(0, 0, 0), V(1, 0, 0), V(1, 0, 1), V(0, 0, 1)),
                "+z": (V(0, 0, 1), V(1, 0, 1), V(1, 1, 1), V(0, 1, 1)),
                "-z": (V(0, 0, 0), V(0, 1, 0), V(1, 1, 0), V(1, 0, 0)),
            }
            spine = "+y" if out > 0 else "-y"
            u0, u1 = d / designs + 0.004, (d + 1) / designs - 0.004
            for key, q in faces.items():
                f = bm.faces.new(q)
                if key == spine:
                    f.material_index = 0
                    # u across the spine (along x), v from bottom to top
                    for loop in f.loops:
                        co = loop.vert.co
                        lx = (co.x - x) * c + (co.y - y) * s
                        across = (lx / sx + 0.5) if out > 0 else (0.5 - lx / sx)
                        loop[uv].uv = (u0 + (u1 - u0) * across, (co.z - (z - sz / 2)) / sz)
                elif key in ("+z", "-z") or key == ("-y" if out > 0 else "+y"):
                    f.material_index = 1
                    for loop in f.loops:
                        co = loop.vert.co
                        loop[uv].uv = (co.x * 4, co.y * 4)
                else:                                   # covers: a plain area of the spine atlas
                    f.material_index = 0
                    for k, loop in enumerate(f.loops):
                        loop[uv].uv = (u0 + 0.01 + 0.01 * (k in (1, 2)), 0.2 + 0.03 * (k in (2, 3)))
        for f in bm.faces:
            f.smooth = False
        me = bpy.data.meshes.new(f"books_{col}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(cover)
        me.materials.append(paper)
        ob = bpy.data.objects.new(f"books_{col}", me)
        bpy.context.scene.collection.objects.link(ob)


# --------------------------------------------------------------------------
# Dedicated builders
# --------------------------------------------------------------------------
def build_bookcase(m):
    p = m.params
    L, D, H, levels, double = p["L"], p["D"], p["H"], p["levels"], p["double"]
    wood, dark = M("teak"), M("walnut")
    rbox((L, D, 0.1), dark, (0, 0, 0.05), bevel=0.004)                                      # plinth
    rbox((L + 0.01, D + 0.02, 0.03), dark, (0, 0, H - 0.015), bevel=0.008)                   # top
    back_y = 0.0 if double else -D / 2 + 0.01
    rbox((L - 0.04, 0.018, H - 0.1), wood, (0, back_y, H / 2 + 0.02), bevel=0.002)           # back
    for s in (-1, 1):
        rbox((0.03, D, H - 0.03), dark, (s * (L / 2 - 0.015), 0, (H - 0.03) / 2), bevel=0.004)
    z0, z1 = 0.1, H - 0.03
    lvl = (z1 - z0) / levels
    for k in range(1, levels):
        rbox((L - 0.06, D - 0.01, 0.025), wood, (0, 0, z0 + k * lvl), bevel=0.003)
    build_books(m.books, None if double else (lambda x, y: 1))


def build_table(m):
    p = m.params
    L, W, H = p["L"], p["W"], p["H"]
    oak, walnut = M("oak"), M("walnut")
    rbox((L, W, 0.04), oak, (0, 0, H - 0.02), bevel=0.012, segs=3)
    for s in (-1, 1):
        rbox((L - 0.2, 0.022, 0.08), oak, (0, s * (W / 2 - 0.08), H - 0.08), bevel=0.003)
        rbox((0.022, W - 0.2, 0.08), oak, (s * (L / 2 - 0.08), 0, H - 0.08), bevel=0.003)
    for sx in (-1, 1):
        for sy in (-1, 1):
            rbox((0.055, 0.055, H - 0.04), walnut, (sx * (L / 2 - 0.06), sy * (W / 2 - 0.06), (H - 0.04) / 2),
                 bevel=0.004, taper=(0.7, 0.7))
    if p.get("lamp"):
        brass, shade = M("brass"), M("green_glass")
        lathe([(0, H), (0.085, H), (0.085, H + 0.012), (0.06, H + 0.025), (0, H + 0.025)], brass)
        tube([(0, 0, H + 0.02), (0, 0, H + 0.33), (0, 0.03, H + 0.37)], 0.009, brass)
        rbox((0.46, 0.13, 0.05), shade, (0, 0.04, H + 0.4), pitch=0.0, bevel=0.025, segs=4,
             cuts=6, bend=0.0)
        rbox((0.4, 0.09, 0.006), M("warm_light"), (0, 0.04, H + 0.372), bevel=0.002)


def build_chair(m):
    seat = mat_for_color(m.params["seat"])
    walnut = M("walnut")
    sh = 0.46
    for sx in (-1, 1):
        rbox((0.036, 0.036, sh - 0.025), walnut, (sx * 0.19, 0.19, (sh - 0.025) / 2), bevel=0.004,
             taper=(0.75, 0.75))                                                             # front legs
        rbox((0.036, 0.036, 0.92), walnut, (sx * 0.19, -0.195, 0.46), bevel=0.004,
             taper=(0.8, 0.8), shear=(0, -0.02))                                             # back posts
        rbox((0.018, 0.36, 0.022), walnut, (sx * 0.19, 0.0, 0.15), bevel=0.003)              # stretchers
    rbox((0.36, 0.018, 0.022), walnut, (0, 0.0, 0.15), bevel=0.003)
    for sy in (-1, 1):
        rbox((0.36, 0.022, 0.06), walnut, (0, sy * 0.19, sh - 0.045), bevel=0.003)           # apron
    for sx in (-1, 1):
        rbox((0.022, 0.36, 0.06), walnut, (sx * 0.19, 0, sh - 0.045), bevel=0.003)
    rbox((0.44, 0.44, 0.02), walnut, (0, 0, sh - 0.012), bevel=0.004)                         # seat board
    cushion((0.42, 0.42, 0.05), seat, (0, 0.005, sh + 0.02), softness=0.3)
    rbox((0.36, 0.022, 0.16), walnut, (0, -0.215, 0.8), bevel=0.006, cuts=8, bend=0.025)      # back rest
    rbox((0.36, 0.02, 0.03), walnut, (0, -0.205, 0.6), bevel=0.004, cuts=8, bend=0.02)        # back rail


def build_office_chair(m):
    plastic, fab, steel = M("black_plastic"), M("dark_fabric"), M("steel")
    for k in range(5):                                                                        # 5-star base
        a = 2 * math.pi * k / 5 + math.pi / 2
        rbox((0.26, 0.045, 0.03), plastic, (0.13 * math.cos(a), 0.13 * math.sin(a), 0.065), yaw=a,
             bevel=0.01, taper=(1.0, 0.8))
        cx, cy = 0.27 * math.cos(a), 0.27 * math.sin(a)
        wheel(0.025, 0.018, M("rubber"), (cx, cy, 0.025), yaw=a + math.pi / 2)              # caster wheel
        rbox((0.03, 0.03, 0.03), plastic, (cx, cy, 0.055), bevel=0.006)
    lathe([(0, 0.06), (0.055, 0.06), (0.055, 0.1), (0.03, 0.12), (0.03, 0.3), (0.022, 0.31),
           (0.022, 0.42), (0, 0.42)], steel)                                                  # gas lift
    rbox((0.3, 0.3, 0.03), plastic, (0, 0, 0.43), bevel=0.01)                                 # mechanism
    cushion((0.48, 0.48, 0.08), fab, (0, 0, 0.48), softness=0.4)                              # seat
    rbox((0.06, 0.05, 0.36), plastic, (0, -0.21, 0.6), pitch=0.0, bevel=0.012, shear=(0, -0.03))
    cushion((0.44, 0.06, 0.52), fab, (0, -0.235, 0.82), softness=0.35)                         # back
    for s in (-1, 1):                                                                         # armrests
        rbox((0.03, 0.04, 0.2), plastic, (s * 0.225, -0.02, 0.6), bevel=0.008)
        rbox((0.05, 0.25, 0.03), plastic, (s * 0.225, 0.0, 0.71), bevel=0.012)


def build_sofa(m):
    p = m.params
    L, D = p["L"], p["D"]
    fab = mat_for_color(p["color"])
    rbox((L - 0.04, D - 0.04, 0.24), fab, (0, 0, 0.19), bevel=0.04, segs=4)                  # base
    n = 2
    cw = (L - 0.32) / n
    for k in range(n):
        x = -L / 2 + 0.16 + cw * (k + 0.5)
        cushion((cw - 0.01, D - 0.25, 0.14), fab, (x, 0.08, 0.38), softness=0.35)              # seat
        cushion((cw - 0.01, 0.18, 0.4), fab, (x, -D / 2 + 0.2, 0.6), pitch=0.0, softness=0.4)  # back
    rbox((L, 0.2, 0.55), fab, (0, -D / 2 + 0.1, 0.55), bevel=0.06, segs=4)                    # back frame
    for s in (-1, 1):
        rbox((0.17, D, 0.32), fab, (s * (L / 2 - 0.085), 0, 0.42), bevel=0.07, segs=5)        # arms
    for sx in (-1, 1):
        for sy in (-1, 1):
            lathe([(0, 0), (0.02, 0), (0.026, 0.07), (0, 0.07)], M("walnut"),
                  (sx * (L / 2 - 0.09), sy * (D / 2 - 0.09), 0.0), segs=16)


def build_coffee_table(m):
    walnut, black = M("walnut"), M("black_metal")
    rbox((1.1, 0.6, 0.04), walnut, (0, 0, 0.42), bevel=0.015, segs=3)
    rbox((1.0, 0.5, 0.02), walnut, (0, 0, 0.12), bevel=0.006)
    for sx in (-1, 1):
        for sy in (-1, 1):
            rbox((0.035, 0.035, 0.4), black, (sx * 0.5, sy * 0.25, 0.2), bevel=0.006)
    rnd = random.Random(5)
    for k in range(3):                                                                        # magazines
        rbox((0.21, 0.28, 0.006), M("magazines"), (0.2 + k * 0.02, 0.02 * k, 0.133 + 0.006 * k),
             yaw=rnd.uniform(-0.4, 0.4), bevel=0.001)


def build_plant(m):
    p = m.params
    large = p["large"]
    rnd = random.Random(p["seed"])
    r, h = (0.22, 0.45) if large else (0.15, 0.32)
    lathe([(0, 0), (r * 0.72, 0), (r * 0.75, 0.02), (r * 0.95, h - 0.05), (r * 1.06, h - 0.045),
           (r * 1.06, h), (r * 0.93, h), (r * 0.9, h - 0.05), (0, h - 0.05)], M("terracotta"), segs=40)
    cylinder(r * 0.88, 0.01, M("soil"), (0, 0, h - 0.035), segs=32)
    leafmat = mat(f"leaf_{p['seed']}", "leaf", G.LEAF2 if p["seed"] % 2 else G.LEAF, uv_m=1.0, two_sided=True)
    stem = M("bark")
    n = 34 if large else 20
    top = h + (0.95 if large else 0.55)
    for k in range(n):
        a = k * 2.39996 + rnd.uniform(-0.2, 0.2)                                              # golden angle
        t = (k + 1) / n
        z_base = h + (top - h) * (0.15 + 0.8 * t ** 0.8)
        rr = rnd.uniform(0.0, 0.04)
        base = (rr * math.cos(a), rr * math.sin(a), z_base)
        tube([(0, 0, h - 0.03), (rr * 0.5 * math.cos(a), rr * 0.5 * math.sin(a), (h + z_base) / 2), base],
             0.004 if large else 0.003, stem, segs=6)
        length = (0.32 if large else 0.2) * rnd.uniform(0.75, 1.1) * (1.15 - 0.4 * t)
        leaf(length, length * 0.38, leafmat, base, a, tilt=rnd.uniform(0.1, 0.7) - 0.3 * (1 - t), droop=0.3)


def build_tree(m):
    rnd = random.Random(m.params["seed"])
    bark = M("bark")
    lathe([(0, 0), (0.2, 0), (0.15, 0.25), (0.13, 1.2), (0.1, 2.4), (0, 2.4)], bark, segs=20, sharp_deg=80)
    crowns = []
    for k in range(4):
        a = k * math.pi / 2 + rnd.uniform(-0.4, 0.4)
        end = (0.7 * math.cos(a), 0.7 * math.sin(a), rnd.uniform(2.6, 3.0))
        tube([(0, 0, 1.9 + 0.1 * k), (0.35 * math.cos(a), 0.35 * math.sin(a), 2.3), end], 0.05, bark, segs=8)
        crowns.append(end)
    fol = mat(f"foliage_tree_{m.params['seed']}", "foliage", G.LEAF if m.params["seed"] % 2 else G.LEAF2, uv_m=1.0)
    for k, (x, y, z) in enumerate(crowns + [(0, 0, 3.4)]):
        blob(rnd.uniform(0.7, 0.95), fol, (x, y, z + 0.2), seed=rnd.randrange(999), squash=0.8, rough=0.22)


def build_bench(m):
    wood, iron = M("teak"), M("black_metal")
    for k in range(4):
        rbox((1.6, 0.09, 0.035), wood, (0, -0.16 + k * 0.105, 0.45), bevel=0.008)
    for k in range(3):
        rbox((1.6, 0.03, 0.09), wood, (0, -0.25 - 0.02 * k, 0.6 + k * 0.12), pitch=0.0, bevel=0.008)
    for s in (-1, 1):
        x = s * 0.68
        tube([(x, 0.18, 0.0), (x, 0.17, 0.43), (x, -0.2, 0.43), (x, -0.22, 0.0)], 0.022, iron, segs=10)
        tube([(x, -0.2, 0.43), (x, -0.27, 0.6), (x, -0.31, 0.88)], 0.02, iron, segs=10)
        tube([(x, 0.2, 0.62), (x, 0.0, 0.62), (x, -0.27, 0.6)], 0.016, iron, segs=10)        # armrest
        tube([(x, 0.18, 0.43), (x, 0.2, 0.62)], 0.016, iron, segs=10)


def build_lamp_post(m):
    iron = M("black_metal")
    lathe([(0, 0), (0.13, 0), (0.13, 0.05), (0.09, 0.12), (0.06, 0.25), (0.05, 0.4), (0.045, 3.2),
           (0.06, 3.25), (0.06, 3.3), (0, 3.3)], iron, segs=24)
    rbox((0.32, 0.32, 0.04), iron, (0, 0, 3.32), bevel=0.01)
    rbox((0.24, 0.24, 0.18), M("warm_light"), (0, 0, 3.43), bevel=0.01)
    for sx in (-1, 1):
        for sy in (-1, 1):
            rbox((0.025, 0.025, 0.2), iron, (sx * 0.13, sy * 0.13, 3.43), bevel=0.004)
    lathe([(0, 3.52), (0.2, 3.52), (0.2, 3.55), (0.05, 3.63), (0.02, 3.68), (0, 3.68)], iron, segs=24)


def build_bike_rack(m):
    steel = M("steel")
    for k in range(4):
        x = -0.9 + k * 0.6
        pts = [(x, -0.3, 0.0), (x, -0.3, 0.55)] + arc((x, 0, 0.55), 0.3, math.pi, 0, 14, "yz")[1:-1] + \
              [(x, 0.3, 0.55), (x, 0.3, 0.0)]
        tube(pts, 0.024, steel, segs=12)
    rbox((2.0, 0.06, 0.012), steel, (-0.0, 0, 0.006), bevel=0.003)


def build_trash_bin(m):
    grey, black = M("grey"), M("black_plastic")
    lathe([(0, 0), (0.15, 0), (0.155, 0.01), (0.17, 0.57), (0.175, 0.58), (0.175, 0.6), (0.165, 0.6),
           (0.16, 0.58), (0.145, 0.03), (0, 0.03)], grey, segs=40, sharp_deg=60)
    lathe([(0.0, 0.5), (0.158, 0.5), (0.0, 0.5005)], black, segs=40)


def build_book_cart(m):
    steel, black = M("steel"), M("black_metal")
    for z in (0.1, 0.35, 0.75):
        rbox((0.9, 0.45, 0.02), steel, (0, 0, z), bevel=0.004)
        for s in (-1, 1):
            rbox((0.9, 0.012, 0.04), steel, (0, s * 0.22, z + 0.02), bevel=0.003)
    for s in (-1, 1):
        rbox((0.02, 0.45, 0.75), mat("perforated", "painted", (0.55, 0.57, 0.6), rough=0.35),
             (s * 0.44, 0, 0.45), bevel=0.004)
        tube([(s * 0.44, -0.2, 0.82), (s * 0.44, -0.2, 0.95), (s * 0.44, 0.2, 0.95), (s * 0.44, 0.2, 0.82)],
             0.012, steel)                                                                     # handles
        for sy in (-1, 1):
            wheel(0.04, 0.025, M("rubber"), (s * 0.38, sy * 0.18, 0.04))
            rbox((0.05, 0.03, 0.05), black, (s * 0.38, sy * 0.18, 0.075), bevel=0.006)
    build_books(m.books, lambda x, y: 1)


def build_computer_desk(m):
    H = 0.74
    white, grey, black = M("white"), M("grey"), M("black_plastic")
    rbox((1.2, 0.7, 0.03), white, (0, 0, H - 0.015), bevel=0.008)
    for s in (-1, 1):
        rbox((0.03, 0.66, H - 0.03), grey, (s * 0.58, 0, (H - 0.03) / 2), bevel=0.005)
    rbox((1.1, 0.02, 0.4), grey, (0, 0.0, 0.35), bevel=0.004)
    rbox((0.25, 0.18, 0.012), black, (0, -0.2, H + 0.006), bevel=0.004)                       # stand base
    rbox((0.04, 0.03, 0.27), black, (0, -0.225, H + 0.15), bevel=0.008)                       # neck
    rbox((0.6, 0.028, 0.36), black, (0, -0.2, H + 0.32), bevel=0.008)                         # monitor
    if m.params.get("signed"):
        signed_screen(0.565, 0.32, (0, -0.1845, H + 0.325), 0.0)
    else:
        rbox((0.565, 0.004, 0.32), M("screen"), (0, -0.1845, H + 0.325), bevel=0.0)
    rbox((0.44, 0.14, 0.018), M("keyboard"), (0, 0.05, H + 0.009), bevel=0.004)
    cushion((0.06, 0.1, 0.03), black, (0.3, 0.06, H + 0.015), softness=0.45)                  # mouse


def build_reception_desk(m):
    walnut, oak, black = M("walnut"), M("oak"), M("black_plastic")
    rbox((2.6, 0.7, 1.05), walnut, (0, 0, 0.525), bevel=0.008)
    rbox((2.7, 0.85, 0.04), oak, (0, 0.05, 1.07), bevel=0.012, segs=3)
    rbox((0.7, 1.9, 1.05), walnut, (-1.65, -0.6, 0.525), bevel=0.008)
    rbox((0.75, 1.95, 0.04), oak, (-1.65, -0.6, 1.07), bevel=0.012, segs=3)
    for k in range(12):                                                                       # front grooves
        rbox((0.012, 0.01, 0.9), oak, (-1.2 + k * 0.22, 0.352, 0.55), bevel=0.002)
    rbox((2.6, 0.02, 0.08), black, (0, 0.345, 0.04), bevel=0.003)                             # kick plate
    rbox((0.6, 0.028, 0.34), black, (0.3, -0.1, 1.3), bevel=0.008)                            # monitor
    rbox((0.565, 0.004, 0.3), M("screen"), (0.3, -0.115, 1.305), yaw=math.pi, bevel=0.0)
    rbox((0.04, 0.03, 0.2), black, (0.3, -0.12, 1.15), bevel=0.008)


def build_security_gate(m):
    alu, black = M("aluminium"), M("black_plastic")
    for s in (-1, 1):
        cylinder(0.035, 1.5, alu, (0, s * 0.215, 0.77), segs=24)
    rbox((0.02, 0.4, 1.35), M("glass"), (0, 0, 0.79), bevel=0.004)
    rbox((0.08, 0.5, 0.06), alu, (0, 0, 1.52), bevel=0.02)
    rbox((0.12, 0.55, 0.04), black, (0, 0, 0.02), bevel=0.01)
    rbox((0.022, 0.3, 0.02), mat("gate_led", "painted", (0.1, 0.6, 1.0), emissive=True), (0, 0, 1.45), bevel=0.0)


def build_magazine_rack(m):
    oak = M("oak")
    for s in (-1, 1):
        rbox((0.03, 0.35, 1.2), oak, (s * 0.585, 0, 0.6), bevel=0.006)
    rbox((1.17, 0.02, 1.15), oak, (0, -0.165, 0.6), bevel=0.004)
    for i in range(3):
        z = 0.15 + i * 0.36
        rbox((1.14, 0.28, 0.02), oak, (0, 0.0, z), roll=0.25, bevel=0.004)                   # slanted shelf
        rbox((1.14, 0.02, 0.06), oak, (0, 0.15, z + 0.01), bevel=0.004)                       # lip
        for k in range(4):                                                                    # magazines
            rbox((0.24, 0.006, 0.3), M("magazines"), (-0.42 + k * 0.28, 0.12, z + 0.17), roll=-0.3, bevel=0.001)
    rbox((1.2, 0.35, 0.03), oak, (0, 0, 1.185), bevel=0.008)


def build_whiteboard(m):
    alu = M("aluminium")
    rbox((1.6, 0.012, 1.0), mat("whiteboard", "painted", (0.97, 0.97, 0.97), rough=0.15), (0, 0.006, 1.4), bevel=0.002)
    for z in (0.895, 1.905):
        rbox((1.68, 0.025, 0.03), alu, (0, 0.008, z), bevel=0.006)
    for s in (-1, 1):
        rbox((0.03, 0.025, 1.04), alu, (s * 0.825, 0.008, 1.4), bevel=0.006)
    rbox((0.6, 0.07, 0.015), alu, (0, 0.04, 0.895), bevel=0.004)                              # tray
    text(SIGNATURE, 0.07, mat("marker_ink", "plastic", (0.04, 0.12, 0.55), rough=0.35), (0.0, 0.0135, 1.45), math.pi)
    for k, c in enumerate(("black_plastic", "red_plastic", "blue_plastic")):
        rbox((0.13, 0.018, 0.018), M(c), (-0.15 + k * 0.15, 0.045, 0.912), bevel=0.006)


def build_building(m):
    build_generic(m)


BUILDERS = {
    "bookcase": build_bookcase, "table": build_table, "chair": build_chair, "office_chair": build_office_chair,
    "sofa": build_sofa, "coffee_table": build_coffee_table, "plant": build_plant, "tree": build_tree,
    "bench": build_bench, "lamp_post": build_lamp_post, "bike_rack": build_bike_rack,
    "trash_bin": build_trash_bin, "book_cart": build_book_cart, "computer_desk": build_computer_desk,
    "reception_desk": build_reception_desk, "security_gate": build_security_gate,
    "magazine_rack": build_magazine_rack, "whiteboard": build_whiteboard, "building": build_building,
}


# --------------------------------------------------------------------------
# Export and thumbnails
# --------------------------------------------------------------------------
def clear_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)


def join_all(name):
    obs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    if len(obs) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = name
    ob.data.name = name
    return ob


def export_glb(ob, path):
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_yup=False,
                              export_apply=True, export_materials="EXPORT", export_image_format="AUTO",
                              export_extras=False, export_cameras=False, export_lights=False)


def setup_render(samples):
    sc = bpy.context.scene
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            continue
    sc.render.resolution_x = sc.render.resolution_y = 512
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    try:
        sc.eevee.taa_render_samples = samples
    except AttributeError:
        pass
    world = bpy.data.worlds.new("w") if not sc.world else sc.world
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.82, 0.84, 0.87, 1)
    bg.inputs["Strength"].default_value = 0.45
    sc.view_settings.view_transform = "Standard"


def thumbnail(ob, path):
    sc = bpy.context.scene
    for o in list(sc.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)
    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    lo = Vector([min(p[k] for p in pts) for k in range(3)])
    hi = Vector([max(p[k] for p in pts) for k in range(3)])
    center = (lo + hi) / 2
    radius = (hi - lo).length / 2
    big = radius > 4.0
    direction = Vector((0.55, 1.0, 0.75 if not big else 1.6)).normalized()
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 50
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    fov = 2 * math.atan(36 / (2 * cam_data.lens))
    dist = radius / math.sin(fov / 2) * 1.02
    cam.location = center + direction * dist
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.clip_end = dist * 4
    sc.camera = cam
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 2.6
    sun.angle = 0.15
    so = bpy.data.objects.new("sun", sun)
    so.rotation_euler = (math.radians(40), math.radians(-25), math.radians(25))
    sc.collection.objects.link(so)
    fill = bpy.data.lights.new("fill", "SUN")
    fill.energy = 0.6
    fo = bpy.data.objects.new("fill", fill)
    fo.rotation_euler = (math.radians(60), math.radians(30), math.radians(200))
    sc.collection.objects.link(fo)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only = None
    thumbs = True
    samples = 32
    i = 0
    while i < len(argv):
        if argv[i] == "--only":
            only = set(argv[i + 1].split(","))
            i += 1
        elif argv[i] == "--no-thumbs":
            thumbs = False
        elif argv[i] == "--samples":
            samples = int(argv[i + 1])
            i += 1
        i += 1
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_render(samples)
    cat = G.build_catalog((0.02, 0.40))
    out_root = G.ASSETS_DIR
    for name, m in cat.items():
        if only and name not in only:
            continue
        clear_scene()
        BUILDERS.get(m.kind, build_generic)(m)
        ob = join_all(name)
        d = os.path.join(out_root, name)
        os.makedirs(d, exist_ok=True)
        export_glb(ob, os.path.join(d, "visual.glb"))
        tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
        if thumbs:
            thumbnail(ob, os.path.join(d, "thumbnail.png"))
        size = os.path.getsize(os.path.join(d, "visual.glb")) / 1e6
        print(f"BUILT {name}: {tris} triangles, {len(ob.data.materials)} materials, {size:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
