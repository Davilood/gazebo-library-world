#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 David Martín Fortea
# SPDX-License-Identifier: Apache-2.0
"""
Procedural "library" world for Gazebo Jetty, built from reusable models.

Output (folder given with -o):
  models/<model>/model.config + model.sdf + metadata.pbtxt
                 [+ meshes/visual.glb + thumbnails/1.png]
      Every piece of furniture is an independent Gazebo model (chair, table,
      bookcase module, sofa, plant...). They can be reused in other worlds,
      spawned at runtime or uploaded to Gazebo Fuel one by one. Every model
      carries a semantic label (gz Label system) for segmentation cameras.
      If assets/<model>/visual.glb exists (built by assets_src/build_assets.py
      with Blender) it is the visual; the collisions are always simple shapes.
  models/library_demo_robot/
      Small differential-drive robot with 2D lidar, RGB-D camera, semantic
      segmentation camera and IMU (spawned by launch/library.launch.py).
  worlds/library.sdf
      The world: physics, systems, lights and a list of <include> elements.
  worlds/library_people.sdf
      The same world with animated people walking and talking (actors).
  maps/library.pgm + library.yaml
      Occupancy map (Nav2 map_server) generated from the same geometry.
  config/locations.yaml
      Named poses (entrance, aisles, reading area...), checked for free space.
  config/labels.yaml
      Semantic label id -> class name.

Usage:
  cd library
  python3 generate_library.py -o .
  export GZ_SIM_RESOURCE_PATH=$PWD/models:$GZ_SIM_RESOURCE_PATH
  gz sim worlds/library.sdf

Floor plan (metres, origin at the centre): x in [-12, 12], y in [-8, 8]
  - Entrance in the south wall (x in [-1, 1]) with security gates and a reception desk.
  - West: bookcase aisles (0.9 m modules) and wall bookcases.
  - East: reading area with tables and computer desks.
  - North-east: two study rooms with doors.
  - North-west: lounge with sofas.
  - Outside (south): a paved plaza with trees, benches, lamp posts and a bike rack.
"""
import argparse
import math
import os
import random
import shutil


# --------------------------------------------------------------------------
# General parameters
# --------------------------------------------------------------------------
SDF_VERSION = "1.10"
AUTHOR = "David Martín Fortea"
AUTHOR_EMAIL = "davidmfortea@gmail.com"     # optional: shown on Gazebo Fuel (model.config and metadata.pbtxt)
# Content (models, meshes, textures, worlds, maps): CC BY 4.0. Code (this generator, scripts, launch): Apache-2.0.
# LICENSE is the exact name Gazebo Fuel uses for CC BY 4.0 (Fuel only accepts Creative Commons licenses).
LICENSE = "Creative Commons Attribution 4.0 International"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
GITHUB_USER = "Davilood"
COPYRIGHT_YEAR = 2026
NOTICE = (f"<!-- Copyright {COPYRIGHT_YEAR} {AUTHOR} (GitHub: {GITHUB_USER}).\n"
          f"     Licensed under CC BY 4.0: {LICENSE_URL}\n"
          f"     You may share and adapt it for any purpose if you give appropriate credit. -->\n")
MODEL_VERSION = "2.0"
# Built visual meshes and thumbnails (assets_src/build_assets.py, run with Blender)
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
OUTDOOR_LABELS = {"tree", "bench", "lamp_post", "bike_rack"}
FUEL_CATEGORY = {"building": "Architecture", "tree": "Nature", "plant": "Nature", "bench": "Outdoor",
                 "lamp_post": "Outdoor", "bike_rack": "Outdoor", "computer_desk": "Office",
                 "whiteboard": "Office", "robot": "Robots"}
PREFIX = "library_"   # model name prefix, avoids clashes with other models on the resource path
X_MIN, X_MAX, Y_MIN, Y_MAX = -12.0, 12.0, -8.0, 8.0
WALL_T = 0.2          # wall thickness
WALL_H = 3.0          # wall height
MODULE_L = 0.9        # length of one bookcase module
MAP_RES = 0.05        # m/pixel
MAP_MARGIN = 0.5      # margin around the building in the map
GROUND_SIZE = 100.0   # ground plane side (m): robots can drive out of the door without falling
LOCATION_CLEARANCE = 0.35   # free radius (m) required around every named location
ROUTE_CLEARANCE = 0.25      # free radius (m) required along the routes of the walking people
ROBOT_NAME = "robot"        # name and topic namespace of the demo robot
# Ceiling lamps: a point light and an emissive panel at each (x, y)
LAMPS = [(lx, ly) for lx in (-8.0, -3.0, 2.5, 8.0) for ly in (-4.5, 0.0, 5.5)]

# Semantic label ids (gz Label system). 0 is the background: ground and sky.
LABELS = {
    "building": 1, "bookcase": 2, "table": 3, "chair": 4, "sofa": 5, "plant": 6,
    "computer_desk": 7, "reception_desk": 8, "security_gate": 9, "trash_bin": 10,
    "book_cart": 11, "magazine_rack": 12, "whiteboard": 13, "bench": 14, "lamp_post": 15,
    "bike_rack": 16, "tree": 17, "person": 20, "robot": 30,
}

# Animated people (CC-BY 4.0, "actor" by Mingfei on Gazebo Fuel). Downloaded and cached on first use.
ACTOR_URL = "https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes"

# Colours (RGB 0-1)
WALL = (0.90, 0.88, 0.83)
SKIRT = (0.35, 0.25, 0.18)
FLOOR = (0.68, 0.55, 0.40)
WOOD_DARK = (0.36, 0.23, 0.13)
WOOD_MED = (0.55, 0.38, 0.22)
WOOD_LIGHT = (0.74, 0.58, 0.40)
METAL = (0.62, 0.63, 0.65)
BLACK = (0.07, 0.07, 0.08)
WHITE = (0.95, 0.95, 0.95)
GREY = (0.45, 0.46, 0.48)
FAB_BLUE = (0.18, 0.28, 0.45)
FAB_GREEN = (0.24, 0.38, 0.30)
FAB_RED = (0.50, 0.14, 0.14)
FAB_GREY = (0.35, 0.36, 0.40)
LEAF = (0.17, 0.40, 0.15)
LEAF2 = (0.24, 0.50, 0.20)
POT = (0.72, 0.42, 0.28)
GLASS = (0.70, 0.85, 0.95)
CARPET_BLUE = (0.30, 0.36, 0.48)
CARPET_RED = (0.45, 0.18, 0.16)
SCREEN = (0.10, 0.12, 0.16)
GRASS = (0.36, 0.50, 0.27)
PAVING = (0.62, 0.60, 0.57)
CEILING = (0.93, 0.92, 0.89)
LAMP_LIGHT = (1.0, 0.96, 0.88)
BARK = (0.33, 0.24, 0.16)

BOOK_COLORS = [
    (0.45, 0.10, 0.10), (0.12, 0.18, 0.38), (0.15, 0.30, 0.18), (0.42, 0.28, 0.15),
    (0.70, 0.55, 0.25), (0.82, 0.76, 0.62), (0.10, 0.10, 0.10), (0.30, 0.38, 0.45),
    (0.35, 0.12, 0.20), (0.60, 0.25, 0.12), (0.85, 0.85, 0.80), (0.20, 0.35, 0.40),
]


def rot(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return x * c - y * s, x * s + y * c


def fmt(*v):
    out = []
    for a in v:
        if isinstance(a, float):
            t = f"{a:.4f}".rstrip("0").rstrip(".")
            out.append("0" if t in ("-0", "") else t)
        else:
            out.append(str(a))
    return " ".join(out)


def material(color, rough=0.8, metal=0.0, spec=0.1, emissive=None):
    r, g, b = color
    em = f"<emissive>{fmt(*emissive)} 1</emissive>" if emissive else ""
    return (
        f"<material><ambient>{fmt(r, g, b)} 1</ambient><diffuse>{fmt(r, g, b)} 1</diffuse>"
        f"<specular>{spec} {spec} {spec} 1</specular>{em}"
        f"<pbr><metal><roughness>{rough}</roughness><metalness>{metal}</metalness></metal></pbr></material>"
    )


def label_plugin(label):
    return (f"<plugin filename=\"gz-sim-label-system\" name=\"gz::sim::systems::Label\">"
            f"<label>{LABELS[label]}</label></plugin>")


# --------------------------------------------------------------------------
# Model (prototype): parts in local coordinates
# --------------------------------------------------------------------------
class Model:
    """A Gazebo model. Every part is expressed in the model's local frame.

    Besides the SDF it keeps, in local coordinates:
      footprints -> floor-plan outlines of the parts that cross the height band (map)
      books      -> books (the Blender build turns them into meshes)
      preview    -> visual primitives (box / cyl / sphere with colour), used by the Blender
                    build for the parts that have no dedicated builder
      col_prims  -> collision primitives, used for the inertia and the overlap checks
    If assets/<name>/visual.glb exists (built by assets_src/build_assets.py), the SDF uses that
    mesh as the visual and keeps the simple primitives as collisions.
    """

    def __init__(self, name, description, band, label, collision_cover=False, kind=None, params=None,
                 tags=(), static=True, mass=None):
        self.name = name
        self.description = description
        self.band = band
        self.label = label
        self.collision_cover = collision_cover   # if True, visuals do not count for the map
        self.kind = kind or label                # Blender builder to use
        self.params = dict(params or {})
        self.tags = list(tags)
        self.static = static
        self.mass = mass
        self.visuals = []                        # primitive visuals (fallback without a .glb)
        self.collisions = []
        self.col_prims = []                      # ("box", x, y, z, sx, sy, sz, yaw) / ("cyl", x, y, z, r, h)
        self.sdf_extra = []                      # visuals that always stay in the SDF (ceiling planes)
        self.footprints = []
        self.books = []
        self.preview = []
        self.n = 0

    def _in_band(self, z0, z1):
        return z1 > self.band[0] and z0 < self.band[1]

    def box(self, x, y, z, sx, sy, sz, color, yaw=0.0, collide=True, visual=True,
            rough=0.8, metal=0.0, shadows=True, emissive=None):
        self.n += 1
        nm = f"p{self.n}"
        pose = f"<pose>{fmt(x, y, z)} 0 0 {fmt(yaw)}</pose>"
        geom = f"<geometry><box><size>{fmt(sx, sy, sz)}</size></box></geometry>"
        if visual:
            cs = "" if shadows else "<cast_shadows>false</cast_shadows>"
            mat = material(color, rough, metal, emissive=emissive)
            self.visuals.append(f"<visual name='{nm}_v'>{pose}{geom}{mat}{cs}</visual>")
            self.preview.append(("box", x, y, z, sx, sy, sz, yaw, color))
        if collide:
            self.collisions.append(f"<collision name='{nm}_c'>{pose}{geom}</collision>")
            self.col_prims.append(("box", x, y, z, sx, sy, sz, yaw))
        if (collide or (visual and not self.collision_cover)) and self._in_band(z - sz / 2, z + sz / 2):
            pts = []
            for cx, cy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                px, py = rot(cx * sx / 2, cy * sy / 2, yaw)
                pts.append((x + px, y + py))
            self.footprints.append(("poly", pts))

    def cyl(self, x, y, z, r, h, color, collide=True, visual=True, rough=0.8, metal=0.0):
        self.n += 1
        nm = f"p{self.n}"
        pose = f"<pose>{fmt(x, y, z)} 0 0 0</pose>"
        geom = f"<geometry><cylinder><radius>{fmt(r)}</radius><length>{fmt(h)}</length></cylinder></geometry>"
        if visual:
            self.visuals.append(f"<visual name='{nm}_v'>{pose}{geom}{material(color, rough, metal)}</visual>")
            self.preview.append(("cyl", x, y, z, r, h, color))
        if collide:
            self.collisions.append(f"<collision name='{nm}_c'>{pose}{geom}</collision>")
            self.col_prims.append(("cyl", x, y, z, r, h))
        if (collide or (visual and not self.collision_cover)) and self._in_band(z - h / 2, z + h / 2):
            self.footprints.append(("circle", x, y, r))

    def sphere(self, x, y, z, r, color, rough=0.9):
        """Visual-only sphere (foliage)."""
        self.n += 1
        nm = f"p{self.n}"
        pose = f"<pose>{fmt(x, y, z)} 0 0 0</pose>"
        geom = f"<geometry><sphere><radius>{fmt(r)}</radius></sphere></geometry>"
        self.visuals.append(f"<visual name='{nm}_v'>{pose}{geom}{material(color, rough)}</visual>")
        self.preview.append(("sphere", x, y, z, r, color))
        if not self.collision_cover and self._in_band(z - r, z + r):
            self.footprints.append(("circle", x, y, r))

    def plane_down(self, x, y, z, sx, sy, color, emissive=None, rough=0.9):
        """Visual-only plane facing down (-z). Planes are one-sided: it is seen from below
        (ceiling, lamps) and is invisible from above, so the top view still shows the inside."""
        self.n += 1
        nm = f"p{self.n}"
        pose = f"<pose>{fmt(x, y, z)} 0 0 0</pose>"
        geom = f"<geometry><plane><normal>0 0 -1</normal><size>{fmt(sx, sy)}</size></plane></geometry>"
        self.sdf_extra.append(f"<visual name='{nm}_v'>{pose}{geom}{material(color, rough, emissive=emissive)}"
                              f"<cast_shadows>false</cast_shadows></visual>")

    def book(self, x, y, z, sx, sy, sz, yaw, color_idx):
        self.books.append((x, y, z, sx, sy, sz, yaw, color_idx))

    # ---------- physics ----------
    def inertial(self):
        """Mass properties from the collision primitives (uniform density, total = self.mass)."""
        items = []
        for p in self.col_prims:
            if p[0] == "box":
                _, x, y, z, sx, sy, sz, yaw = p
                v = sx * sy * sz
                c, s_ = math.cos(yaw), math.sin(yaw)
                ixx, iyy, izz = (sy * sy + sz * sz) / 12, (sx * sx + sz * sz) / 12, (sx * sx + sy * sy) / 12
                # rotate the diagonal tensor about z
                I = [[c * c * ixx + s_ * s_ * iyy, c * s_ * (ixx - iyy), 0.0],
                     [c * s_ * (ixx - iyy), s_ * s_ * ixx + c * c * iyy, 0.0],
                     [0.0, 0.0, izz]]
            else:
                _, x, y, z, r, h = p
                v = math.pi * r * r * h
                ixx = (3 * r * r + h * h) / 12
                I = [[ixx, 0, 0], [0, ixx, 0], [0, 0, r * r / 2]]
            items.append((v, (x, y, z), I))
        vt = sum(i[0] for i in items)
        com = [sum(v * c[k] for v, c, _ in items) / vt for k in range(3)]
        T = [[0.0] * 3 for _ in range(3)]
        for v, c, I in items:
            m = self.mass * v / vt
            d = [c[k] - com[k] for k in range(3)]
            d2 = sum(x * x for x in d)
            for a in range(3):
                for b in range(3):
                    T[a][b] += m * (I[a][b] + (d2 if a == b else 0.0) - d[a] * d[b])
        return com, T

    # ---------- output ----------
    def write(self, models_dir):
        d = os.path.join(models_dir, self.name)
        os.makedirs(d, exist_ok=True)
        asset = os.path.join(ASSETS_DIR, self.name)
        glb = os.path.join(asset, "visual.glb")
        if os.path.isfile(glb):
            os.makedirs(os.path.join(d, "meshes"), exist_ok=True)
            shutil.copy2(glb, os.path.join(d, "meshes", "visual.glb"))
            vis = ["<visual name='visual'><geometry><mesh><uri>meshes/visual.glb</uri></mesh></geometry></visual>"]
        else:
            vis = list(self.visuals)
            if self.books:
                write_books_obj(os.path.join(d, "meshes"), self.books)
                vis.append(f"<visual name='books'><geometry><mesh><uri>model://{self.name}/meshes/books.obj"
                           f"</uri></mesh></geometry></visual>")
        thumb = os.path.join(asset, "thumbnail.png")
        if os.path.isfile(thumb):
            os.makedirs(os.path.join(d, "thumbnails"), exist_ok=True)
            shutil.copy2(thumb, os.path.join(d, "thumbnails", "1.png"))
        inertial = ""
        if not self.static:
            com, T = self.inertial()
            inertial = (f"<inertial><pose>{fmt(*[float(c) for c in com])} 0 0 0</pose><mass>{fmt(float(self.mass))}</mass>"
                        f"<inertia><ixx>{T[0][0]:.6g}</ixx><ixy>{T[0][1]:.6g}</ixy><ixz>{T[0][2]:.6g}</ixz>"
                        f"<iyy>{T[1][1]:.6g}</iyy><iyz>{T[1][2]:.6g}</iyz><izz>{T[2][2]:.6g}</izz></inertia></inertial>")
        body = "\n      ".join(([inertial] if inertial else []) + vis + self.sdf_extra + self.collisions)
        with open(os.path.join(d, "model.sdf"), "w") as f:
            f.write(f"""<?xml version="1.0" ?>
{NOTICE}<sdf version="{SDF_VERSION}">
  <model name="{self.name}">
    <static>{"true" if self.static else "false"}</static>
    <link name="link">
      {body}
    </link>
    {label_plugin(self.label)}
  </model>
</sdf>
""")
        author = f"<name>{AUTHOR}</name>" + (f"<email>{AUTHOR_EMAIL}</email>" if AUTHOR_EMAIL else "")
        with open(os.path.join(d, "model.config"), "w") as f:
            f.write(f"""<?xml version="1.0" ?>
{NOTICE}<model>
  <name>{self.name}</name>
  <version>{MODEL_VERSION}</version>
  <sdf version="{SDF_VERSION}">model.sdf</sdf>
  <author>{author}</author>
  <description>{self.description}</description>
</model>
""")
        tags = ["library", "indoor" if self.label not in OUTDOOR_LABELS else "outdoor", self.label.replace("_", " ")]
        tags += [t for t in self.tags if t not in tags]
        if not self.static:
            tags.append("movable")
        email = f' email: "{AUTHOR_EMAIL}"' if AUTHOR_EMAIL else ""
        with open(os.path.join(d, "metadata.pbtxt"), "w") as f:
            f.write(f'name: "{self.name}"\n'
                    f'description: "{self.description}"\n'
                    f'version: {MODEL_VERSION.split(".")[0]}\n'
                    f'authors {{ name: "{AUTHOR}"{email} }}\n'
                    f'legal {{ copyright: "Copyright {COPYRIGHT_YEAR} {AUTHOR}" license: "{LICENSE}" }}\n'
                    + "".join(f'tags: "{t}"\n' for t in tags)
                    + f'categories {{ first: "{FUEL_CATEGORY.get(self.label, "Furniture")}" }}\n'
                    f'model {{ file: "model.sdf" file_format {{ name: "sdformat" version {{ major: 1 minor: 10 }} }} }}\n')


def write_books_obj(mesh_dir, books):
    """All the books of a model in a single mesh, grouped by colour."""
    os.makedirs(mesh_dir, exist_ok=True)
    with open(os.path.join(mesh_dir, "books.mtl"), "w") as f:
        for i, (r, g, b) in enumerate(BOOK_COLORS):
            f.write(f"newmtl book_{i}\nKa {r*0.5:.3f} {g*0.5:.3f} {b*0.5:.3f}\nKd {r:.3f} {g:.3f} {b:.3f}\n"
                    f"Ks 0.05 0.05 0.05\nNs 10\nd 1.0\nillum 2\n\n")
    by_col = {}
    for bk in books:
        by_col.setdefault(bk[7], []).append(bk)
    lines = ["mtllib books.mtl", "o books"]
    vi = ni = 1
    for col, group in sorted(by_col.items()):
        verts, norms, faces = [], [], []
        for (cx, cy, cz, sx, sy, sz, yaw, _) in group:
            c, s = math.cos(yaw), math.sin(yaw)
            for dz in (-1, 1):
                for dy in (-1, 1):
                    for dx in (-1, 1):
                        lx, ly = dx * sx / 2, dy * sy / 2
                        verts.append(f"v {cx + lx*c - ly*s:.4f} {cy + lx*s + ly*c:.4f} {cz + dz*sz/2:.4f}")
            for nx, ny, nz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                norms.append(f"vn {nx*c - ny*s:.4f} {nx*s + ny*c:.4f} {nz}")

            def V(dx, dy, dz):
                return vi + dz * 4 + dy * 2 + dx
            quads = [
                ((V(1, 0, 0), V(1, 1, 0), V(1, 1, 1), V(1, 0, 1)), 0),
                ((V(0, 0, 0), V(0, 0, 1), V(0, 1, 1), V(0, 1, 0)), 1),
                ((V(0, 1, 0), V(0, 1, 1), V(1, 1, 1), V(1, 1, 0)), 2),
                ((V(0, 0, 0), V(1, 0, 0), V(1, 0, 1), V(0, 0, 1)), 3),
                ((V(0, 0, 1), V(1, 0, 1), V(1, 1, 1), V(0, 1, 1)), 4),
                ((V(0, 0, 0), V(0, 1, 0), V(1, 1, 0), V(1, 0, 0)), 5),
            ]
            for q, n in quads:
                nn = ni + n
                faces.append(f"f {q[0]}//{nn} {q[1]}//{nn} {q[2]}//{nn}")
                faces.append(f"f {q[0]}//{nn} {q[2]}//{nn} {q[3]}//{nn}")
            vi += 8
            ni += 6
        lines += verts + norms + [f"usemtl book_{col}"] + faces
    with open(os.path.join(mesh_dir, "books.obj"), "w") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# Model catalogue (each function builds ONE model at its origin)
# Convention: the front of every piece of furniture faces local +y.
# --------------------------------------------------------------------------
def m_bookcase(name, band, seed, double=True, H=2.1, levels=5, fill=0.95):
    """0.9 m bookcase module. Double-sided, or single-sided wall unit (back towards -y)."""
    rng = random.Random(seed)
    L = MODULE_L
    D = 0.6 if double else 0.36
    kind = "double-sided" if double else "wall"
    m = Model(name, f"{kind.capitalize()} library bookcase module ({L} m x {D} m x {H} m) filled with books.",
              band, label="bookcase", collision_cover=True,
              params=dict(L=MODULE_L, D=0.6 if double else 0.36, H=H, levels=levels, double=double),
              tags=["bookcase", "shelf", "books"])
    m.box(0, 0, H / 2, L, D, H, WOOD_MED, visual=False)                  # single collision
    m.box(0, 0, 0.05, L, D, 0.1, WOOD_DARK, collide=False)                 # plinth
    m.box(0, 0, H - 0.015, L, D + 0.02, 0.03, WOOD_DARK, collide=False)    # top
    back_y = 0.0 if double else -D / 2 + 0.01
    m.box(0, back_y, H / 2, L, 0.02, H, WOOD_MED, collide=False)           # back panel
    for s in (-1, 1):
        m.box(s * (L / 2 - 0.015), 0, H / 2, 0.03, D, H - 0.03, WOOD_DARK, collide=False)
    z0, z1 = 0.1, H - 0.03
    lvl_h = (z1 - z0) / levels
    board_t = 0.025
    for k in range(1, levels):
        m.box(0, 0, z0 + k * lvl_h, L - 0.06, D - 0.01, board_t, WOOD_MED, collide=False)

    half_d = D / 2 if double else D - 0.02
    for s in ((1, -1) if double else (1,)):
        for k in range(levels):
            base = z0 + k * lvl_h + (board_t / 2 if k > 0 else 0)
            usable_h = lvl_h - board_t
            level_fill = fill if rng.random() > 0.08 else rng.uniform(0.3, 0.7)
            cur, end, series = -L / 2 + 0.035, L / 2 - 0.035, 0
            while cur < end:
                if series == 0:
                    if rng.random() > level_fill:
                        cur += rng.uniform(0.04, 0.18)
                        continue
                    if rng.random() < 0.18:      # series: same colour and size
                        series = rng.randint(3, 9)
                        s_col = rng.randrange(len(BOOK_COLORS))
                        s_w = rng.uniform(0.022, 0.04)
                        s_h = usable_h * rng.uniform(0.62, 0.9)
                        s_d = rng.uniform(0.15, min(0.24, half_d - 0.05))
                if series > 0:
                    col, bw, bh, bd = s_col, s_w, s_h, s_d
                    series -= 1
                else:
                    col = rng.randrange(len(BOOK_COLORS))
                    bw = rng.uniform(0.016, 0.055)
                    bh = usable_h * rng.uniform(0.55, 0.93)
                    bd = rng.uniform(0.13, min(0.25, half_d - 0.04))
                if cur + bw > end:
                    break
                front = s * (D / 2 - 0.015 - rng.uniform(0, 0.02))
                m.book(cur + bw / 2, front - s * bd / 2, base + bh / 2, bw, bd, bh, 0.0, col)
                cur += bw + rng.uniform(0.0, 0.004)
    return m


def m_table(name, band, L=1.8, W=0.9, H=0.75, lamp=True):
    m = Model(name, f"Wooden table, {L} x {W} m" + (", with a reading lamp." if lamp else "."), band, label="table",
              params=dict(L=L, W=W, H=H, lamp=lamp), tags=["table", "wood"])
    m.box(0, 0, H - 0.02, L, W, 0.04, WOOD_LIGHT, rough=0.5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.box(sx * (L / 2 - 0.06), sy * (W / 2 - 0.06), (H - 0.04) / 2, 0.05, 0.05, H - 0.04, WOOD_DARK)
    if lamp:
        m.cyl(0, 0, H + 0.01, 0.08, 0.02, METAL, rough=0.3, metal=0.9)
        m.cyl(0, 0, H + 0.2, 0.012, 0.38, METAL, rough=0.3, metal=0.9)
        m.box(0, 0, H + 0.4, 0.5, 0.12, 0.06, FAB_GREEN, rough=0.4)
    return m


def m_chair(name, band, seat):
    m = Model(name, "Wooden chair with an upholstered seat. Front faces +y.", band, label="chair",
              params=dict(seat=seat), tags=["chair", "seat", "wood"], static=False, mass=5.0)
    sh = 0.46
    m.box(0, 0, sh, 0.44, 0.44, 0.05, seat)
    m.box(0, -0.2, sh + 0.25, 0.42, 0.04, 0.42, WOOD_DARK)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.box(sx * 0.19, sy * 0.19, (sh - 0.025) / 2, 0.035, 0.035, sh - 0.025, WOOD_DARK)
    return m


def m_office_chair(name, band):
    m = Model(name, "Swivel office chair. Front faces +y.", band, label="chair", kind="office_chair",
              tags=["chair", "office chair", "seat"], static=False, mass=11.0)
    m.cyl(0, 0, 0.04, 0.3, 0.08, BLACK, rough=0.4)             # star base with the casters, down to the floor
    m.cyl(0, 0, 0.25, 0.03, 0.4, METAL, rough=0.3, metal=0.9)
    m.box(0, 0, 0.48, 0.48, 0.48, 0.07, BLACK, rough=0.6)
    m.box(0, -0.22, 0.8, 0.44, 0.05, 0.55, BLACK, rough=0.6)
    return m


def m_sofa(name, band, L, color):
    m = Model(name, f"{L} m sofa. Front faces +y.", band, label="sofa",
              params=dict(L=L, D=0.85, color=color), tags=["sofa", "couch", "seat"])
    D = 0.85
    m.box(0, 0, 0.2, L, D, 0.3, color)
    m.box(0, 0.05, 0.42, L - 0.3, D - 0.2, 0.14, color)
    m.box(0, -D / 2 + 0.1, 0.6, L, 0.2, 0.5, color)
    for s in (-1, 1):
        m.box(s * (L / 2 - 0.08), 0, 0.45, 0.16, D, 0.3, color)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.box(sx * (L / 2 - 0.08), sy * (D / 2 - 0.08), 0.025, 0.05, 0.05, 0.05, BLACK)
    return m


def m_coffee_table(name, band):
    m = Model(name, "Low coffee table.", band, label="table", kind="coffee_table", tags=["table", "coffee table"])
    m.box(0, 0, 0.42, 1.1, 0.6, 0.04, WOOD_DARK, rough=0.4)
    m.box(0, 0, 0.12, 1.0, 0.5, 0.02, WOOD_DARK)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.box(sx * 0.5, sy * 0.25, 0.2, 0.04, 0.04, 0.4, BLACK)
    return m


def m_plant(name, band, seed, large):
    rng = random.Random(seed)
    m = Model(name, f"{'Large' if large else 'Small'} potted indoor plant.", band, label="plant",
              params=dict(large=large, seed=seed), tags=["plant", "pot", "decoration"])
    r, h = (0.22, 0.45) if large else (0.15, 0.32)
    m.cyl(0, 0, h / 2, r, h, POT, rough=0.9)
    m.cyl(0, 0, h + 0.25, 0.025, 0.5, WOOD_DARK)
    for _ in range(rng.randint(4, 7)):
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0.05, 0.22)
        m.sphere(d * math.cos(a), d * math.sin(a), h + rng.uniform(0.45, 0.95) * (1.2 if large else 0.8),
                 rng.uniform(0.15, 0.25) * (1.0 if large else 0.7), rng.choice([LEAF, LEAF2]))
    return m


def m_book_cart(name, band, seed):
    rng = random.Random(seed)
    m = Model(name, "Metal book return cart loaded with books.", band, label="book_cart",
              tags=["cart", "trolley", "books"], static=False, mass=28.0)
    for z in (0.1, 0.35, 0.75):
        m.box(0, 0, z, 0.9, 0.45, 0.02, METAL, rough=0.4, metal=0.8)
    for sx in (-1, 1):
        m.box(sx * 0.44, 0, 0.45, 0.02, 0.45, 0.75, METAL, rough=0.4, metal=0.8)
        for sy in (-1, 1):
            m.cyl(sx * 0.38, sy * 0.18, 0.04, 0.04, 0.08, BLACK)
    for zb in (0.11, 0.36, 0.76):
        cur = -0.42
        while cur < 0.38:
            bw = rng.uniform(0.02, 0.05)
            bh = rng.uniform(0.18, 0.28)
            m.book(cur + bw / 2, 0, zb + 0.01 + bh / 2, bw, rng.uniform(0.15, 0.22), bh, 0.0,
                   rng.randrange(len(BOOK_COLORS)))
            cur += bw + 0.003
    return m


def m_computer_desk(name, band, signed=False):
    desc = "Computer desk with monitor and keyboard. The user sits on the +y side."
    if signed:
        desc += " The monitor shows the author's GitHub user."
    m = Model(name, desc, band, label="computer_desk", tags=["desk", "computer", "monitor", "office"])
    m.params = dict(signed=signed)
    H = 0.74
    m.box(0, 0, H - 0.015, 1.2, 0.7, 0.03, WHITE, rough=0.4)
    for s in (-1, 1):
        m.box(s * 0.58, 0, (H - 0.03) / 2, 0.03, 0.66, H - 0.03, GREY)
    m.box(0, -0.2, H + 0.02, 0.25, 0.18, 0.01, BLACK)
    m.box(0, -0.22, H + 0.15, 0.04, 0.04, 0.26, BLACK)
    m.box(0, -0.2, H + 0.32, 0.6, 0.03, 0.36, BLACK, rough=0.3)
    m.box(0, -0.18, H + 0.32, 0.56, 0.005, 0.32, SCREEN, rough=0.1)
    m.box(0, 0.05, H + 0.01, 0.45, 0.15, 0.015, GREY)
    m.box(0, 0.0, 0.35, 1.1, 0.02, 0.4, GREY)
    return m


def m_trash_bin(name, band):
    m = Model(name, "Metal trash bin.", band, label="trash_bin", tags=["bin", "trash", "waste basket"],
              static=False, mass=3.0)
    m.cyl(0, 0, 0.3, 0.17, 0.6, GREY, rough=0.5, metal=0.6)
    return m


def m_security_gate(name, band):
    m = Model(name, "Anti-theft security gate post for the library entrance.", band, label="security_gate", tags=["gate", "security", "entrance"])
    m.box(0, 0, 0.75, 0.08, 0.5, 1.5, GREY, rough=0.3, metal=0.5)
    m.box(0, 0, 0.02, 0.12, 0.55, 0.04, BLACK)
    return m


def m_reception_desk(name, band):
    m = Model(name, "L-shaped reception desk with a monitor. The librarian stands on the -y side.", band, label="reception_desk",
              tags=["desk", "reception", "counter"])
    m.box(0, 0, 0.525, 2.6, 0.7, 1.05, WOOD_DARK, rough=0.5)
    m.box(0, 0.05, 1.07, 2.7, 0.85, 0.04, WOOD_LIGHT, rough=0.4)
    m.box(-1.65, -0.6, 0.525, 0.7, 1.9, 1.05, WOOD_DARK, rough=0.5)
    m.box(0.3, -0.1, 1.27, 0.5, 0.03, 0.32, BLACK, rough=0.3)
    return m


def m_magazine_rack(name, band):
    m = Model(name, "Wooden magazine rack with magazines.", band, label="magazine_rack", tags=["rack", "magazines"])
    m.box(0, 0, 0.6, 1.2, 0.35, 1.2, WOOD_LIGHT)
    for i, c in enumerate((BOOK_COLORS[0], BOOK_COLORS[4], BOOK_COLORS[7])):
        m.box(0, 0.16, 0.3 + i * 0.35, 1.1, 0.04, 0.25, c, collide=False)
    return m


def m_whiteboard(name, band):
    m = Model(name, "Wall-mounted whiteboard.", band, label="whiteboard", tags=["whiteboard", "board", "office"])
    m.box(0, 0, 1.4, 1.6, 0.03, 1.0, WHITE, rough=0.2)
    m.box(0, 0.0, 1.4, 1.68, 0.02, 1.08, GREY, collide=False)
    return m


def m_tree(name, band, seed):
    rng = random.Random(seed)
    m = Model(name, "Outdoor deciduous tree.", band, label="tree", params=dict(seed=seed), tags=["tree", "nature"])
    m.cyl(0, 0, 1.2, 0.13, 2.4, BARK, rough=0.95)
    for _ in range(rng.randint(6, 9)):
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0.2, 0.8)
        m.sphere(d * math.cos(a), d * math.sin(a), rng.uniform(2.6, 3.6), rng.uniform(0.6, 0.9),
                 rng.choice([LEAF, LEAF2]))
    return m


def m_bench(name, band):
    m = Model(name, "Outdoor wooden bench, 1.6 m. Front faces +y.", band, label="bench", tags=["bench", "seat", "park"])
    for k in range(4):                                                       # seat slats
        m.box(0, -0.16 + k * 0.105, 0.45, 1.6, 0.09, 0.035, WOOD_MED, rough=0.6)
    for k in range(3):                                                       # backrest slats
        m.box(0, -0.24, 0.6 + k * 0.12, 1.6, 0.03, 0.09, WOOD_MED, rough=0.6)
    for s in (-1, 1):
        m.box(s * 0.68, 0.0, 0.22, 0.06, 0.42, 0.44, BLACK, metal=0.7, rough=0.4)
        m.box(s * 0.68, -0.24, 0.62, 0.06, 0.04, 0.42, BLACK, metal=0.7, rough=0.4)
    return m


def m_lamp_post(name, band):
    m = Model(name, "Outdoor street lamp, 3.5 m.", band, label="lamp_post", tags=["lamp", "street light"])
    m.cyl(0, 0, 0.1, 0.12, 0.2, BLACK, metal=0.7, rough=0.4)
    m.cyl(0, 0, 1.75, 0.05, 3.5, BLACK, metal=0.7, rough=0.4)
    m.box(0, 0, 3.55, 0.36, 0.36, 0.12, BLACK, metal=0.7, rough=0.4)
    m.box(0, 0, 3.45, 0.3, 0.3, 0.1, LAMP_LIGHT, collide=False, emissive=LAMP_LIGHT)
    return m


def m_bike_rack(name, band):
    m = Model(name, "Steel bike rack with 4 hoops (2.4 m).", band, label="bike_rack", tags=["bike rack", "bicycle"])
    for k in range(4):
        x = -0.9 + k * 0.6
        for s in (-1, 1):
            m.box(x, s * 0.3, 0.4, 0.04, 0.04, 0.8, METAL, metal=0.9, rough=0.3)
        m.box(x, 0, 0.8, 0.04, 0.64, 0.04, METAL, metal=0.9, rough=0.3)
    return m


def m_building(name, band):
    """Walls, columns, windows and carpets: the fixed shell of THIS library."""
    m = Model(name, "Library building: walls, doors, columns, windows, floor, ceiling, carpets and the plaza.", band,
              label="building", tags=["building", "walls", "library"])

    def wall(x0, y0, x1, y1):
        L = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        m.box(cx, cy, WALL_H / 2, L, WALL_T, WALL_H, WALL, yaw=yaw)
        nx, ny = -math.sin(yaw), math.cos(yaw)
        for s in (-1, 1):                                                    # skirting boards
            off = s * (WALL_T / 2 + 0.006)
            m.box(cx + nx * off, cy + ny * off, 0.05, L, 0.012, 0.1, SKIRT, yaw=yaw, collide=False)

    h = WALL_T / 2
    wall(X_MIN - h, Y_MIN, -1.0, Y_MIN)
    wall(1.0, Y_MIN, X_MAX + h, Y_MIN)
    wall(X_MIN - h, Y_MAX, X_MAX + h, Y_MAX)
    wall(X_MIN, Y_MIN, X_MIN, Y_MAX)
    wall(X_MAX, Y_MIN, X_MAX, Y_MAX)
    m.box(0, Y_MIN, WALL_H - 0.3, 2.0, WALL_T, 0.6, WALL)                    # entrance lintel
    yr = 4.6                                                                 # study rooms
    wall(4.0, yr, 5.0, yr)
    wall(6.0, yr, 9.0, yr)
    wall(10.0, yr, X_MAX, yr)
    wall(4.0, yr - h, 4.0, Y_MAX)
    wall(8.0, yr, 8.0, Y_MAX)
    for cx in (5.5, 9.5):                                                    # door lintels
        m.box(cx, yr, WALL_H - 0.45, 1.0, WALL_T, 0.9, WALL)
    for cx, cy in ((-0.6, -3.5), (-0.6, 2.25)):                              # columns
        m.box(cx, cy, WALL_H / 2, 0.5, 0.5, WALL_H, WALL)
        m.box(cx, cy, 0.05, 0.52, 0.52, 0.1, SKIRT, collide=False)
    # windows (visual only, above the map height band)
    yin = Y_MAX - WALL_T / 2 - 0.01
    for cx in (-9.0, -5.5, -2.0, 1.5, 6.0, 10.0):
        m.box(cx, yin, 1.75, 2.0, 0.02, 1.5, GLASS, collide=False, rough=0.05)
        for dz in (-0.78, 0.78):
            m.box(cx, yin - 0.01, 1.75 + dz, 2.1, 0.04, 0.06, WHITE, collide=False)
        for dx in (-1.03, 0, 1.03):
            m.box(cx + dx, yin - 0.01, 1.75, 0.06, 0.04, 1.5, WHITE, collide=False)
    xin = X_MAX - WALL_T / 2 - 0.01
    for cy in (-5.5, -1.5, 2.0):
        m.box(xin, cy, 1.75, 0.02, 2.0, 1.5, GLASS, collide=False, rough=0.05)
        for dz in (-0.78, 0.78):
            m.box(xin - 0.01, cy, 1.75 + dz, 0.04, 2.1, 0.06, WHITE, collide=False)
        for dy in (-1.03, 0, 1.03):
            m.box(xin - 0.01, cy + dy, 1.75, 0.04, 0.06, 1.5, WHITE, collide=False)
    # floor (visual only: the ground plane is the collision) and carpets on top of it,
    # all very thin and below the map height band
    m.box(0, 0, 0.002, X_MAX - X_MIN + WALL_T, Y_MAX - Y_MIN + WALL_T, 0.004, FLOOR, collide=False,
          rough=0.45, shadows=False)
    m.box(5.0, -0.75, 0.007, 6.4, 6.0, 0.006, CARPET_BLUE, collide=False, rough=1.0, shadows=False)
    m.box(-7.0, 6.4, 0.007, 6.0, 2.4, 0.006, CARPET_RED, collide=False, rough=1.0, shadows=False)
    m.box(0, -7.3, 0.007, 2.0, 1.2, 0.006, GREY, collide=False, rough=1.0, shadows=False)
    # ceiling and lamp panels: one-sided planes seen only from inside (the top view stays open)
    m.plane_down(0, 0, WALL_H, X_MAX - X_MIN + WALL_T, Y_MAX - Y_MIN + WALL_T, CEILING)
    for lx, ly in LAMPS:
        m.plane_down(lx, ly, WALL_H - 0.01, 1.2, 0.6, LAMP_LIGHT, emissive=LAMP_LIGHT)
    # plaza in front of the entrance (outside the map)
    m.box(0, Y_MIN - 3.0, 0.002, 14.0, 5.8, 0.004, PAVING, collide=False, rough=0.9, shadows=False)
    m.box(0, Y_MIN - 3.0, 0.005, 2.4, 5.8, 0.004, GREY, collide=False, rough=0.9, shadows=False)
    return m


def build_catalog(band):
    P = PREFIX
    cat = {}

    def add(m):
        cat[m.name] = m

    for i, v in enumerate("abc"):
        add(m_bookcase(f"{P}bookcase_double_{v}", band, seed=100 + i, double=True))
        add(m_bookcase(f"{P}bookcase_wall_{v}", band, seed=200 + i, double=False))
    for i, v in enumerate("ab"):
        add(m_bookcase(f"{P}bookcase_low_{v}", band, seed=300 + i, double=False, H=1.7, levels=4))
    add(m_table(f"{P}reading_table", band))
    add(m_table(f"{P}study_table", band, L=1.6, W=1.0))
    for nm, col in (("blue", FAB_BLUE), ("red", FAB_RED), ("green", FAB_GREEN), ("grey", FAB_GREY)):
        add(m_chair(f"{P}chair_{nm}", band, col))
    add(m_office_chair(f"{P}office_chair", band))
    add(m_sofa(f"{P}sofa_green", band, 2.0, FAB_GREEN))
    add(m_sofa(f"{P}sofa_red", band, 2.0, FAB_RED))
    add(m_sofa(f"{P}sofa_small_blue", band, 1.6, FAB_BLUE))
    add(m_coffee_table(f"{P}coffee_table", band))
    for i in (1, 2):
        add(m_plant(f"{P}plant_large_{i}", band, seed=400 + i, large=True))
        add(m_plant(f"{P}plant_small_{i}", band, seed=500 + i, large=False))
    add(m_book_cart(f"{P}book_cart", band, seed=600))
    add(m_computer_desk(f"{P}computer_desk", band))
    add(m_computer_desk(f"{P}computer_desk_signed", band, signed=True))
    add(m_trash_bin(f"{P}trash_bin", band))
    add(m_security_gate(f"{P}security_gate", band))
    add(m_reception_desk(f"{P}reception_desk", band))
    add(m_magazine_rack(f"{P}magazine_rack", band))
    add(m_whiteboard(f"{P}whiteboard", band))
    add(m_building(f"{P}building", band))
    for i in (1, 2):
        add(m_tree(f"{P}tree_{i}", band, seed=700 + i))
    add(m_bench(f"{P}bench", band))
    add(m_lamp_post(f"{P}lamp_post", band))
    add(m_bike_rack(f"{P}bike_rack", band))
    return cat


# --------------------------------------------------------------------------
# World: model instances with their poses
# --------------------------------------------------------------------------
def _obbs(model, x, y, yaw):
    """Collision primitives of a placed model as yaw-only boxes: (cx, cy, hx, hy, yaw, z0, z1).
    Cylinders are approximated by their bounding square."""
    out = []
    for p in model.col_prims:
        if p[0] == "box":
            _, px, py, pz, sx, sy, sz, pyaw = p
        else:
            _, px, py, pz, r, h = p
            sx = sy = 2 * r
            sz, pyaw = h, 0.0
        dx, dy = rot(px, py, yaw)
        out.append((x + dx, y + dy, sx / 2, sy / 2, yaw + pyaw, pz - sz / 2, pz + sz / 2))
    return out


def _overlap(a, b, eps=0.002):
    """Separating-axis test for two yaw-only boxes (overlaps deeper than eps)."""
    if a[6] <= b[5] + eps or b[6] <= a[5] + eps:
        return False
    for yaw in (a[4], b[4]):
        ux, uy = math.cos(yaw), math.sin(yaw)
        for ax, ay in ((ux, uy), (-uy, ux)):
            def proj(o):
                c = o[0] * ax + o[1] * ay
                e = (abs(o[2] * (math.cos(o[4]) * ax + math.sin(o[4]) * ay)) +
                     abs(o[3] * (-math.sin(o[4]) * ax + math.cos(o[4]) * ay)))
                return c - e, c + e
            a0, a1 = proj(a)
            b0, b1 = proj(b)
            if a1 <= b0 + eps or b1 <= a0 + eps:
                return False
    return True


class World:
    def __init__(self, catalog):
        self.cat = catalog
        self.instances = []          # (model, name, x, y, yaw)
        self.names = set()
        self.footprints, self.books, self.preview = [], [], []
        self.moved, self.dropped = [], []

    def place(self, model, name, x, y, yaw=0.0):
        base, i = name, 1
        while name in self.names:
            i += 1
            name = f"{base}_{i}"
        self.names.add(name)
        self.instances.append((model, name, x, y, yaw))

    def resolve_overlaps(self):
        """Movable models must not start inside anything (the physics engine would push them out
        violently). Each one is checked against everything placed so far; if it overlaps, it is
        moved back (away from what it faces) a few cm at a time, or dropped."""
        kept = []
        boxes = []                                        # obbs of the instances kept so far
        order = sorted(range(len(self.instances)), key=lambda i: not self.cat[self.instances[i][0]].static)
        for i in order:
            model, name, x, y, yaw = self.instances[i]
            m = self.cat[model]
            if m.static:
                kept.append(i)
                boxes.append(_obbs(m, x, y, yaw))
                continue
            dirs = [rot(0, -1, yaw)] + [(math.cos(a), math.sin(a)) for a in
                                        [k * math.pi / 4 for k in range(8)]]
            placed = None
            for step in range(0, 16):
                for dx, dy in (dirs if step else dirs[:1]):
                    nx, ny = x + dx * 0.02 * step, y + dy * 0.02 * step
                    mine = _obbs(m, nx, ny, yaw)
                    if not any(_overlap(a, b) for other in boxes for a in mine for b in other):
                        placed = (nx, ny)
                        break
                if placed:
                    break
            if placed is None:
                self.dropped.append(name)
                continue
            if placed != (x, y):
                self.moved.append((name, round(math.hypot(placed[0] - x, placed[1] - y), 3)))
                self.instances[i] = (model, name, placed[0], placed[1], yaw)
            kept.append(i)
            boxes.append(_obbs(m, placed[0], placed[1], yaw))
        self.instances = [self.instances[i] for i in sorted(kept)]

    def finalize(self):
        """Footprints (map), books and preview primitives in world coordinates."""
        self.resolve_overlaps()
        for model, name, x, y, yaw in self.instances:
            m = self.cat[model]

            def T(px, py):
                dx, dy = rot(px, py, yaw)
                return x + dx, y + dy

            for fp in m.footprints:
                if fp[0] == "poly":
                    self.footprints.append(("poly", [T(px, py) for px, py in fp[1]]))
                else:
                    cx, cy = T(fp[1], fp[2])
                    self.footprints.append(("circle", cx, cy, fp[3]))
            for (bx, by, bz, sx, sy, sz, byaw, c) in m.books:
                wx, wy = T(bx, by)
                self.books.append((wx, wy, bz, sx, sy, sz, byaw + yaw, c))
            for p in m.preview:
                wx, wy = T(p[1], p[2])
                if p[0] == "box":
                    self.preview.append(("box", wx, wy, p[3], p[4], p[5], p[6], p[7] + yaw, p[8]))
                else:
                    self.preview.append((p[0], wx, wy) + tuple(p[3:]))

    def row(self, prefix, variants, rng, name, cx, cy, yaw, n_modules):
        """Row of bookcase modules centred on (cx, cy) along its local x axis."""
        for i in range(n_modules):
            off = (i - (n_modules - 1) / 2) * MODULE_L
            dx, dy = rot(off, 0, yaw)
            self.place(f"{prefix}_{rng.choice(variants)}", f"{name}_m{i}", cx + dx, cy + dy, yaw)


def layout(world, seed):
    rng = random.Random(seed)
    P = PREFIX
    w = world
    w.place(f"{P}building", "building", 0, 0)

    # --- Bookcases: 5 double rows x 2 blocks (5 modules = 4.5 m) ---
    for i, rx in enumerate([-10.0, -8.2, -6.4, -4.6, -2.8]):
        w.row(f"{P}bookcase_double", "abc", rng, f"row_south_{i}", rx, -3.5, math.pi / 2, 5)
        w.row(f"{P}bookcase_double", "abc", rng, f"row_north_{i}", rx, 2.25, math.pi / 2, 5)
    xw = X_MIN + WALL_T / 2 + 0.18
    w.row(f"{P}bookcase_wall", "abc", rng, "west_wall_1", xw, -3.5, -math.pi / 2, 5)
    w.row(f"{P}bookcase_wall", "abc", rng, "west_wall_2", xw, 2.25, -math.pi / 2, 5)
    w.row(f"{P}bookcase_wall", "abc", rng, "south_wall", -7.0, Y_MIN + WALL_T / 2 + 0.18, 0.0, 6)
    yn = Y_MAX - WALL_T / 2 - 0.18
    w.row(f"{P}bookcase_low", "ab", rng, "study_room_1", 6.0, yn, math.pi, 3)
    w.row(f"{P}bookcase_low", "ab", rng, "study_room_2", 10.0, yn, math.pi, 3)

    # --- Entrance ---
    w.place(f"{P}security_gate", "gate_left", -0.7, -7.1)
    w.place(f"{P}security_gate", "gate_right", 0.7, -7.1)
    w.place(f"{P}reception_desk", "reception_desk", 3.4, -6.4)
    w.place(f"{P}office_chair", "reception_chair", 3.6, -7.2, rng.uniform(-0.4, 0.4))

    # --- Reading area: 2x2 tables with up to 6 chairs each ---
    colours = ["blue", "red", "green", "grey"]
    for ti, (tx, ty) in enumerate([(3.4, -2.6), (6.6, -2.6), (3.4, 1.1), (6.6, 1.1)]):
        w.place(f"{P}reading_table", f"reading_table_{ti}", tx, ty)
        for si, ox in enumerate((-0.55, 0.0, 0.55)):
            for side in (-1, 1):
                if rng.random() < 0.15:          # some chairs are missing
                    continue
                pull = rng.uniform(0.0, 0.3) if rng.random() < 0.4 else 0.0
                yaw = (0.0 if side < 0 else math.pi) + rng.uniform(-0.25, 0.25)   # facing the table
                w.place(f"{P}chair_{colours[ti]}", f"chair_t{ti}_{si}_{'s' if side < 0 else 'n'}",
                        tx + ox + rng.uniform(-0.05, 0.05), ty + side * (0.68 + pull), yaw)

    # --- Computer desks (east wall) ---
    xd = X_MAX - WALL_T / 2 - 0.36
    for i, cy in enumerate((-4.6, -3.2, -1.8, -0.4, 1.0, 2.4)):
        desk = f"{P}computer_desk_signed" if i == 0 else f"{P}computer_desk"     # one monitor is signed
        w.place(desk, f"computer_desk_{i}", xd, cy, math.pi / 2)
        w.place(f"{P}office_chair", f"computer_chair_{i}", xd - 0.75 - rng.uniform(0, 0.25),
                cy + rng.uniform(-0.15, 0.15), -math.pi / 2 + rng.uniform(-0.5, 0.5))

    # --- Study rooms ---
    for ri, cx in enumerate((6.0, 10.0)):
        w.place(f"{P}study_table", f"study_table_{ri}", cx, 6.2)
        for side in (-1, 1):
            for k, ox in enumerate((-0.4, 0.4)):
                if rng.random() < 0.2:
                    continue
                w.place(f"{P}chair_grey", f"chair_room{ri}_{k}_{'s' if side < 0 else 'n'}", cx + ox,
                        6.2 + side * 0.75, (0.0 if side < 0 else math.pi) + rng.uniform(-0.3, 0.3))
        w.place(f"{P}whiteboard", f"whiteboard_room_{ri}", cx + (1.88 if ri == 0 else -1.88), 6.2,
                math.pi / 2 if ri == 0 else -math.pi / 2)

    # --- Lounge ---
    w.place(f"{P}sofa_green", "sofa_1", -8.5, 7.25, math.pi)
    w.place(f"{P}sofa_red", "sofa_2", -5.3, 7.25, math.pi)
    w.place(f"{P}sofa_small_blue", "sofa_3", -10.6, 5.9, -math.pi / 2)
    w.place(f"{P}coffee_table", "coffee_table_1", -8.5, 6.2)
    w.place(f"{P}coffee_table", "coffee_table_2", -5.3, 6.2)
    w.place(f"{P}magazine_rack", "magazine_rack", -2.0, 7.55)

    # --- Random elements ---
    plant_spots = [(-11.4, 7.4), (-3.4, 7.4), (1.5, 7.4), (3.4, 4.0), (11.4, 4.0), (-1.4, -7.4),
                   (1.5, -4.6), (8.4, -5.2), (11.4, -7.4), (-0.6, 5.5), (-11.4, -6.6)]
    rng.shuffle(plant_spots)
    for i, (px, py) in enumerate(plant_spots[:rng.randint(6, 9)]):
        kind = rng.choice(["large_1", "large_2", "large_1", "small_1", "small_2"])
        w.place(f"{P}plant_{kind}", f"plant_{i}", px, py, rng.uniform(0, 2 * math.pi))
    bin_spots = [(1.4, -5.3), (8.6, 3.3), (-0.6, -1.4), (11.5, -5.6), (-0.9, 7.5), (-11.5, -0.6)]
    rng.shuffle(bin_spots)
    for i, (bx, by) in enumerate(bin_spots[:3]):
        w.place(f"{P}trash_bin", f"trash_bin_{i}", bx, by)
    # (x, y, yaw, max random turn). In the aisles they stay against one side to leave room.
    cart_spots = [(-9.1, -0.6, 0.0, 0.3), (-5.5, -0.6, 0.0, 0.3), (-7.62, 3.4, math.pi / 2, 0.05),
                  (-4.02, -4.6, math.pi / 2, 0.05), (-1.6, 4.9, 0.3, 0.3), (1.8, 3.6, 0.2, 0.3)]
    rng.shuffle(cart_spots)
    for i, (cx, cy, cyaw, jit) in enumerate(cart_spots[:2]):
        w.place(f"{P}book_cart", f"book_cart_{i}", cx, cy, cyaw + rng.uniform(-jit, jit))

    # --- Plaza outside the entrance. No random numbers here, so the indoor layout does not change
    #     it had before the plaza existed.
    yp = Y_MIN - 3.0
    for i, (tx, ty) in enumerate([(-5.5, yp - 1.2), (5.5, yp - 1.2), (-9.5, Y_MIN - 2.0), (9.5, Y_MIN - 2.0)]):
        w.place(f"{P}tree_{1 + i % 2}", f"tree_{i}", tx, ty, i * 1.3)
    w.place(f"{P}bench", "bench_0", -2.4, yp, -math.pi / 2)                  # both face the path
    w.place(f"{P}bench", "bench_1", 2.4, yp, math.pi / 2)
    for i, lx in enumerate((-1.6, 1.6)):
        w.place(f"{P}lamp_post", f"lamp_post_{i}", lx, Y_MIN - 5.3)
    w.place(f"{P}bike_rack", "bike_rack", 4.8, Y_MIN - 1.0)


# --------------------------------------------------------------------------
# Named locations and people (both checked against the occupancy map)
# --------------------------------------------------------------------------
ROW_XS = [-10.0, -8.2, -6.4, -4.6, -2.8]      # double bookcase rows (centre x)


def aisle_xs():
    """Centre x of the 5 aisles between the west wall bookcases and the double rows."""
    edges = [X_MIN + WALL_T / 2 + 0.36] + [e for rx in ROW_XS for e in (rx - 0.3, rx + 0.3)]
    return [round((edges[2 * i] + edges[2 * i + 1]) / 2, 2) for i in range(len(ROW_XS))]


def candidate_locations():
    """(name, x, y, yaw, description). Blocked ones are dropped later."""
    h = math.pi / 2
    L = [
        ("plaza", 0.0, Y_MIN - 2.5, h, "Outside, on the plaza in front of the entrance"),
        ("entrance_hall", 0.0, -5.6, h, "Inside the entrance, past the security gates"),
        ("reception", 3.0, -5.2, -h, "In front of the reception desk"),
        ("main_corridor", 0.6, -0.6, h, "Central corridor between the stacks and the reading area"),
        ("stacks_cross_corridor", -6.4, -0.6, math.pi, "Corridor that crosses the stacks"),
        ("reading_area", 5.0, -0.75, 0.0, "Between the four reading tables"),
        ("computer_area", 9.6, -1.1, 0.0, "In front of the computer desks (east wall)"),
        ("study_room_1_door", 5.5, 4.0, h, "Outside the door of study room 1"),
        ("study_room_1", 4.65, 5.4, 0.0, "Inside study room 1"),
        ("study_room_2_door", 9.5, 4.0, h, "Outside the door of study room 2"),
        ("study_room_2", 11.35, 5.4, math.pi, "Inside study room 2"),
        ("lounge", -7.0, 5.1, h, "Lounge with sofas (north-west)"),
    ]
    for i, ax in enumerate(aisle_xs(), 1):
        L.append((f"aisle_{i}_south", ax, -3.5, h, f"Aisle {i}, south block of the stacks"))
        L.append((f"aisle_{i}_north", ax, 2.25, -h, f"Aisle {i}, north block of the stacks"))
    return L


def people_candidates():
    """Walking people: (name, [candidate routes]). Each route is a closed polyline; the first
    route that is free is used. Talking people: (name, x, y, yaw)."""
    walkers = [
        ("visitor_corridor", [[(0.6, -6.2), (0.6, 3.8)]]),
        ("reader_loop", [[(2.2, -0.75), (8.2, -0.75), (8.2, -4.3), (2.2, -4.3)]]),
        ("aisle_browser", [[(x, -5.2), (x, 4.0)] for x in (aisle_xs()[3], aisle_xs()[1], aisle_xs()[2])]),
        ("lounge_walker", [[(-9.8, 5.0), (2.6, 5.0)], [(-9.8, 5.0), (-1.4, 5.0)], [(-9.8, 5.0), (-3.4, 5.0)]]),
    ]
    talkers = [
        ("chat_a", -2.7, 6.3, 0.0),
        ("chat_b", -1.7, 6.3, math.pi),
        ("reception_visitor", 4.1, -5.55, -math.pi / 2),
    ]
    return walkers, talkers


class FreeSpace:
    """Queries on the occupancy map image (254 = free). Outside the map counts as free (plaza)."""

    def __init__(self, img):
        self.img, self.px = img, img.load()
        self.W, self.H = img.size
        self.ox, self.oy = X_MIN - MAP_MARGIN, Y_MIN - MAP_MARGIN

    def is_free(self, x, y, r):
        n = int(math.ceil(r / MAP_RES))
        cx = int((x - self.ox) / MAP_RES)
        cy = self.H - 1 - int((y - self.oy) / MAP_RES)
        for dy in range(-n, n + 1):
            for dx in range(-n, n + 1):
                if dx * dx + dy * dy > n * n:
                    continue
                u, v = cx + dx, cy + dy
                if 0 <= u < self.W and 0 <= v < self.H and self.px[u, v] != 254:
                    return False
        return True

    def route_free(self, pts, r):
        loop = pts + [pts[0]]
        for (x0, y0), (x1, y1) in zip(loop, loop[1:]):
            n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 0.1))
            for k in range(n + 1):
                if not self.is_free(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, r):
                    return False
        return True


def actor_walking(name, pts, speed=0.8, turn=1.0, delay=0.0):
    """A person walking around a closed polyline, turning on the spot at every corner."""
    loop = pts + [pts[0]]
    yaws = [math.atan2(y1 - y0, x1 - x0) for (x0, y0), (x1, y1) in zip(loop, loop[1:])]
    wps, t = [], 0.0
    prev = yaws[0]
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(loop, loop[1:])):
        yaw = yaws[i]
        while yaw - prev > math.pi:                                          # turn the short way
            yaw -= 2 * math.pi
        while yaw - prev < -math.pi:
            yaw += 2 * math.pi
        if i > 0:
            t += turn
        wps.append((t, x0, y0, yaw))
        t += math.hypot(x1 - x0, y1 - y0) / speed
        wps.append((t, x1, y1, yaw))
        prev = yaw
    nxt = yaws[0]                                                            # turn back to the start
    while nxt - prev > math.pi:
        nxt -= 2 * math.pi
    while nxt - prev < -math.pi:
        nxt += 2 * math.pi
    t += turn
    wps.append((t, loop[-1][0], loop[-1][1], nxt))
    body = "\n".join(f"          <waypoint><time>{fmt(float(tt))}</time><pose>{fmt(float(x), float(y))} 1 0 0 "
                     f"{fmt(float(a))}</pose></waypoint>" for tt, x, y, a in wps)
    return f"""    <actor name="{name}">
      <skin><filename>{ACTOR_URL}/walk.dae</filename><scale>1.0</scale></skin>
      <animation name="walk">
        <filename>{ACTOR_URL}/walk.dae</filename>
        <interpolate_x>true</interpolate_x>
      </animation>
      <script>
        <loop>true</loop>
        <delay_start>{fmt(float(delay))}</delay_start>
        <auto_start>true</auto_start>
        <trajectory id="0" type="walk" tension="1">
{body}
        </trajectory>
      </script>
      {label_plugin("person")}
    </actor>"""


def actor_talking(name, x, y, yaw):
    pose = f"{fmt(float(x), float(y))} 1 0 0 {fmt(float(yaw))}"
    return f"""    <actor name="{name}">
      <skin><filename>{ACTOR_URL}/talk_b.dae</filename><scale>1.0</scale></skin>
      <animation name="talk_b">
        <filename>{ACTOR_URL}/talk_b.dae</filename>
        <scale>0.055</scale>
        <interpolate_x>true</interpolate_x>
      </animation>
      <script>
        <loop>true</loop>
        <auto_start>true</auto_start>
        <trajectory id="0" type="talk_b">
          <waypoint><time>0</time><pose>{pose}</pose></waypoint>
          <waypoint><time>30</time><pose>{pose}</pose></waypoint>
        </trajectory>
      </script>
      {label_plugin("person")}
    </actor>"""


# --------------------------------------------------------------------------
# Demo robot
# --------------------------------------------------------------------------
def write_robot(models_dir):
    """Differential-drive robot (0.36 m wide, TurtleBot-like) with 2D lidar, RGB-D camera,
    semantic segmentation camera and IMU. Gazebo topics live under /<ROBOT_NAME>/ and the
    launch file bridges them to ROS 2 (config/bridge.yaml)."""
    name = f"{PREFIX}demo_robot"
    d = os.path.join(models_dir, name)
    os.makedirs(d, exist_ok=True)
    R = ROBOT_NAME
    blue = material((0.15, 0.35, 0.65), rough=0.4)
    dark = material(BLACK, rough=0.5)
    wheels = ""
    for side, sy in (("left", 0.16), ("right", -0.16)):
        wheels += f"""
    <link name="{side}_wheel">
      <pose>0 {sy} 0.05 -1.5708 0 0</pose>
      <inertial><mass>0.3</mass><inertia><ixx>0.00021</ixx><iyy>0.00021</iyy><izz>0.000375</izz>
        <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
      <collision name="collision"><geometry><cylinder><radius>0.05</radius><length>0.03</length></cylinder></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
      <visual name="visual"><geometry><cylinder><radius>0.05</radius><length>0.03</length></cylinder></geometry>{dark}</visual>
    </link>
    <joint name="{side}_wheel_joint" type="revolute">
      <parent>base_link</parent><child>{side}_wheel</child>
      <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis>
    </joint>"""
    casters = ""
    for k, cx in enumerate((0.13, -0.13)):
        casters += f"""
      <collision name="caster_{k}_collision"><pose>{cx} 0 0.025 0 0 0</pose><geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>0</mu><mu2>0</mu2></ode></friction></surface></collision>
      <visual name="caster_{k}_visual"><pose>{cx} 0 0.025 0 0 0</pose><geometry><sphere><radius>0.025</radius></sphere></geometry>{dark}</visual>"""
    sdf = f"""<?xml version="1.0" ?>
{NOTICE}<sdf version="{SDF_VERSION}">
  <model name="{name}">
    <link name="base_link">
      <inertial><pose>0 0 0.11 0 0 0</pose><mass>4.0</mass>
        <inertia><ixx>0.0372</ixx><iyy>0.0372</iyy><izz>0.0648</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <collision name="chassis_collision"><pose>0 0 0.11 0 0 0</pose>
        <geometry><cylinder><radius>0.18</radius><length>0.12</length></cylinder></geometry></collision>
      <visual name="chassis_visual"><pose>0 0 0.11 0 0 0</pose>
        <geometry><cylinder><radius>0.18</radius><length>0.12</length></cylinder></geometry>{blue}</visual>
      <visual name="lidar_visual"><pose>0 0 0.195 0 0 0</pose>
        <geometry><cylinder><radius>0.04</radius><length>0.05</length></cylinder></geometry>{dark}</visual>
      <visual name="camera_visual"><pose>0.17 0 0.13 0 0 0</pose>
        <geometry><box><size>0.03 0.08 0.03</size></box></geometry>{dark}</visual>{casters}

      <sensor name="lidar" type="gpu_lidar">
        <pose>0 0 0.21 0 0 0</pose>
        <topic>/{R}/scan</topic>
        <gz_frame_id>lidar_link</gz_frame_id>
        <update_rate>10</update_rate>
        <always_on>true</always_on>
        <visualize>true</visualize>
        <lidar>
          <scan><horizontal><samples>360</samples><resolution>1</resolution>
            <min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal></scan>
          <range><min>0.12</min><max>12.0</max><resolution>0.01</resolution></range>
          <noise><type>gaussian</type><mean>0</mean><stddev>0.01</stddev></noise>
        </lidar>
      </sensor>
      <sensor name="camera" type="rgbd_camera">
        <pose>0.18 0 0.13 0 0 0</pose>
        <topic>/{R}/camera</topic>
        <gz_frame_id>camera_link</gz_frame_id>
        <update_rate>15</update_rate>
        <always_on>true</always_on>
        <camera>
          <horizontal_fov>1.047</horizontal_fov>
          <image><width>320</width><height>240</height></image>
          <clip><near>0.1</near><far>20</far></clip>
        </camera>
      </sensor>
      <sensor name="semantic" type="segmentation">
        <pose>0.18 0 0.13 0 0 0</pose>
        <topic>/{R}/semantic</topic>
        <gz_frame_id>camera_link</gz_frame_id>
        <update_rate>10</update_rate>
        <always_on>true</always_on>
        <camera>
          <segmentation_type>semantic</segmentation_type>
          <horizontal_fov>1.047</horizontal_fov>
          <image><width>320</width><height>240</height></image>
          <clip><near>0.1</near><far>20</far></clip>
        </camera>
      </sensor>
      <sensor name="imu" type="imu">
        <pose>0 0 0.11 0 0 0</pose>
        <topic>/{R}/imu</topic>
        <gz_frame_id>imu_link</gz_frame_id>
        <update_rate>100</update_rate>
        <always_on>true</always_on>
      </sensor>
    </link>{wheels}

    <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
      <left_joint>left_wheel_joint</left_joint>
      <right_joint>right_wheel_joint</right_joint>
      <wheel_separation>0.32</wheel_separation>
      <wheel_radius>0.05</wheel_radius>
      <topic>/{R}/cmd_vel</topic>
      <odom_topic>/{R}/odom</odom_topic>
      <tf_topic>/{R}/tf</tf_topic>
      <frame_id>odom</frame_id>
      <child_frame_id>base_link</child_frame_id>
      <odom_publish_frequency>30</odom_publish_frequency>
      <max_linear_velocity>0.8</max_linear_velocity>
      <min_linear_velocity>-0.8</min_linear_velocity>
      <max_angular_velocity>2.0</max_angular_velocity>
      <min_angular_velocity>-2.0</min_angular_velocity>
      <max_linear_acceleration>1.5</max_linear_acceleration>
      <min_linear_acceleration>-1.5</min_linear_acceleration>
      <max_angular_acceleration>4.0</max_angular_acceleration>
      <min_angular_acceleration>-4.0</min_angular_acceleration>
    </plugin>
    {label_plugin("robot")}
  </model>
</sdf>
"""
    with open(os.path.join(d, "model.sdf"), "w") as f:
        f.write(sdf)
    with open(os.path.join(d, "model.config"), "w") as f:
        f.write(f"""<?xml version="1.0" ?>
{NOTICE}<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="{SDF_VERSION}">model.sdf</sdf>
  <author><name>{AUTHOR}</name></author>
  <description>Demo differential-drive robot with 2D lidar, RGB-D camera, semantic segmentation camera and IMU.</description>
</model>
""")


# --------------------------------------------------------------------------
# World and map output
# --------------------------------------------------------------------------
def lights_sdf():
    out = ["""    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.55 0.53 0.5 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <direction>-0.4 0.3 -0.9</direction>
    </light>"""]
    for k, (lx, ly) in enumerate(LAMPS, 1):
        out.append(f"""    <light type="point" name="ceiling_light_{k}">
      <cast_shadows>false</cast_shadows>
      <pose>{lx} {ly} 2.8 0 0 0</pose>
      <diffuse>0.32 0.30 0.27 1</diffuse>
      <specular>0.05 0.05 0.05 1</specular>
      <attenuation><range>9</range><constant>0.6</constant><linear>0.08</linear><quadratic>0.01</quadratic></attenuation>
    </light>""")
    return "\n".join(out)


def write_world(w, path, step, world_name="library", extra="", note="", uri_base="model://"):
    incs = "\n".join(
        f"    <include>\n      <uri>{uri_base}{model}</uri>\n      <name>{name}</name>\n"
        f"      <pose>{fmt(float(x), float(y))} 0 0 0 {fmt(float(yaw))}</pose>\n    </include>"
        for (model, name, x, y, yaw) in w.instances)
    step_name = f"{step * 1000:g}ms"
    with open(path, "w") as f:
        f.write(f"""<?xml version="1.0" ?>
{NOTICE}<!-- Library world generated with generate_library.py for Gazebo Jetty.{note}
     The models/ folder must be on GZ_SIM_RESOURCE_PATH. -->
<sdf version="{SDF_VERSION}">
  <world name="{world_name}">
    <physics name="{step_name}" type="ignored">
      <max_step_size>{step}</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>

    <scene>
      <ambient>0.45 0.44 0.42 1</ambient>
      <background>0.75 0.82 0.9 1</background>
      <shadows>true</shadows>
      <grid>false</grid>
    </scene>

{lights_sdf()}

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>{fmt(GROUND_SIZE, GROUND_SIZE)}</size></plane></geometry>
          <surface><friction><ode><mu>0.9</mu><mu2>0.9</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>{fmt(GROUND_SIZE, GROUND_SIZE)}</size></plane></geometry>
          {material(GRASS, rough=0.95, spec=0.05)}
          <cast_shadows>false</cast_shadows>
        </visual>
      </link>
    </model>

{incs}
{extra}
  </world>
</sdf>
""")


def write_map(w, mapdir):
    """Writes the map and returns it as an image (for the free-space checks)."""
    from PIL import Image, ImageDraw          # imported here: Blender's Python imports this module too
    os.makedirs(mapdir, exist_ok=True)
    ox, oy = X_MIN - MAP_MARGIN, Y_MIN - MAP_MARGIN
    W = int(round((X_MAX - X_MIN + 2 * MAP_MARGIN) / MAP_RES))
    H = int(round((Y_MAX - Y_MIN + 2 * MAP_MARGIN) / MAP_RES))

    def px(x, y):
        return ((x - ox) / MAP_RES, H - (y - oy) / MAP_RES)

    img = Image.new("L", (W, H), 205)                                        # unknown outside
    d = ImageDraw.Draw(img)
    d.rectangle([px(X_MIN, Y_MAX), px(X_MAX, Y_MIN)], fill=254)              # free inside
    for fp in w.footprints:
        if fp[0] == "poly":
            d.polygon([px(x, y) for x, y in fp[1]], fill=0)
        else:
            _, cx, cy, r = fp
            (x0, y0), (x1, y1) = px(cx - r, cy + r), px(cx + r, cy - r)
            d.ellipse([x0, y0, x1, y1], fill=0)
    img.save(os.path.join(mapdir, "library.pgm"))
    with open(os.path.join(mapdir, "library.yaml"), "w") as f:
        f.write(f"# Copyright {COPYRIGHT_YEAR} {AUTHOR} (GitHub: {GITHUB_USER}). License: CC BY 4.0, {LICENSE_URL}\n"
                f"image: library.pgm\nmode: trinary\nresolution: {MAP_RES}\n"
                f"origin: [{ox}, {oy}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return img


def write_config(cfgdir, locations):
    os.makedirs(cfgdir, exist_ok=True)
    with open(os.path.join(cfgdir, "locations.yaml"), "w") as f:
        f.write(f"# Named poses in the world frame, generated with generate_library.py.\n"
                f"# The map frame of maps/library.yaml is the same as the Gazebo world frame.\n"
                f"# Every location has at least {LOCATION_CLEARANCE} m of free space around it.\n"
                f"# x, y in metres; yaw in radians (0 = facing +x, east).\n"
                f"frame_id: map\nlocations:\n")
        for name, x, y, yaw, desc in locations:
            f.write(f"  {name}: {{x: {fmt(float(x))}, y: {fmt(float(y))}, yaw: {fmt(float(yaw))}, "
                    f"description: \"{desc}\"}}\n")
    with open(os.path.join(cfgdir, "labels.yaml"), "w") as f:
        f.write("# Semantic label ids set with the gz Label system on every model and person.\n"
                "# Segmentation cameras publish them in labels_map. 0 = background (ground, sky).\n"
                "labels:\n")
        for name, i in sorted(LABELS.items(), key=lambda kv: kv[1]):
            f.write(f"  {i}: {name}\n")


# The layout uses a fixed random sequence, so the world is always the same one.
LAYOUT_SEED = 0


def build(band=(0.02, 0.40)):
    w = World(build_catalog(band))
    layout(w, LAYOUT_SEED)
    w.finalize()
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default="library", help="output folder (default: ./library)")
    ap.add_argument("--step", type=float, default=0.002,
                    help="physics step size in seconds (default: 0.002, real time with DART and the movable furniture)")
    ap.add_argument("--band-min", type=float, default=0.02,
                    help="lowest height (m) drawn as occupied in the map (default: 0.02)")
    ap.add_argument("--band-max", type=float, default=0.40,
                    help="highest height (m) drawn as occupied in the map (default: 0.40)")
    ap.add_argument("--fuel-owner", default=None,
                    help="also write worlds/fuel/*.sdf, which include the models from Gazebo Fuel "
                         "(https://fuel.gazebosim.org/1.0/<owner>/models/...) instead of model://")
    a = ap.parse_args()

    w = build((a.band_min, a.band_max))
    models_dir = os.path.join(a.out, "models")
    if os.path.isdir(models_dir):
        shutil.rmtree(models_dir)
    os.makedirs(models_dir)
    for m in w.cat.values():
        m.write(models_dir)
    write_robot(models_dir)
    img = write_map(w, os.path.join(a.out, "maps"))
    free = FreeSpace(img)

    # named locations that have enough free space around them
    locations = []
    for loc in candidate_locations():
        if free.is_free(loc[1], loc[2], LOCATION_CLEARANCE):
            locations.append(loc)
        else:
            print(f"  location {loc[0]} skipped: less than {LOCATION_CLEARANCE} m of free space")
    write_config(os.path.join(a.out, "config"), locations)

    # people: the first free route of every walker, and the talkers
    walkers, talkers = people_candidates()
    people = []
    for k, (name, routes) in enumerate(walkers):
        route = next((r for r in routes if free.route_free(r, ROUTE_CLEARANCE)), None)
        if route is None:
            print(f"  person {name} skipped: all of its routes are blocked")
            continue
        people.append(actor_walking(name, route, delay=0.0))
    for name, x, y, yaw in talkers:
        if free.is_free(x, y, ROUTE_CLEARANCE):
            people.append(actor_talking(name, x, y, yaw))
        else:
            print(f"  person {name} skipped: not enough free space")

    os.makedirs(os.path.join(a.out, "worlds"), exist_ok=True)
    write_world(w, os.path.join(a.out, "worlds", "library.sdf"), a.step)
    write_world(w, os.path.join(a.out, "worlds", "library_people.sdf"), a.step,
                world_name="library_people", extra="\n".join(people),
                note="\n     With animated people (actors): their meshes are downloaded from Gazebo Fuel on first use."
                     "\n     Actor model: \"actor\" by Mingfei, https://app.gazebosim.org/Mingfei/fuel/models/actor,"
                     "\n     licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Not modified.")
    if a.fuel_owner:
        fuel_dir = os.path.join(a.out, "worlds", "fuel")
        os.makedirs(fuel_dir, exist_ok=True)
        base = f"https://fuel.gazebosim.org/1.0/{a.fuel_owner}/models/"
        fuel_note = f"\n     Every model is downloaded from Gazebo Fuel (owner {a.fuel_owner}): no local files needed."
        write_world(w, os.path.join(fuel_dir, "library.sdf"), a.step, note=fuel_note, uri_base=base)
        write_world(w, os.path.join(fuel_dir, "library_people.sdf"), a.step,
                    world_name="library_people", extra="\n".join(people), note=fuel_note, uri_base=base)

    for name, dist in w.moved:
        print(f"  {name} moved {dist} m so that it does not start inside another object")
    for name in w.dropped:
        print(f"  {name} dropped: no free spot next to its position")
    out = os.path.abspath(a.out)
    print(f"{len(w.cat) + 1} models, {len(w.instances)} instances, {len(w.books)} books, "
          f"{len(locations)} locations, {len(people)} people -> {out}")
    print(f"export GZ_SIM_RESOURCE_PATH={out}/models:$GZ_SIM_RESOURCE_PATH")
    print(f"gz sim {out}/worlds/library.sdf")


if __name__ == "__main__":
    main()
