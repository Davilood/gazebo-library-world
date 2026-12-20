# Library world for Gazebo

A procedurally generated public library for **Gazebo Jetty** (gz-sim 10) and **ROS 2 Lyrical**, built for
robotics work: navigation, SLAM, perception and human-aware navigation.

![Overview](screenshots/overview.jpg)

| ![Stacks](screenshots/aisle.jpg) | ![Reading area with people](screenshots/reading_area.jpg) |
|---|---|
| ![Plaza](screenshots/plaza.jpg) | ![Lounge](screenshots/lounge.jpg) |

What you get:

- **38 reusable models** with textured glTF meshes (PBR materials), simple collision shapes, real masses for
  movable furniture, Gazebo Fuel metadata and thumbnails. Free to use under CC BY 4.0.
- **Two worlds**: `library.sdf`, and `library_people.sdf` with 7 animated people walking and talking.
- A **2D occupancy map** for Nav2 that matches the world geometry.
- **22 named locations** (entrance, aisles, study rooms...), checked for free space.
- **Semantic labels** on every model, for segmentation cameras.
- A **demo robot** (differential drive, 2D lidar, RGB-D camera, segmentation camera, IMU) and a ROS 2
  launch file with the bridge, the map or SLAM, and RViz.
- A **generator** script that rebuilds the models, worlds and map from code.

## Floor plan

The building is 24 x 16 m, with a plaza outside the entrance.

- **Entrance** on the south wall, with security gates and an L-shaped reception desk.
- **Stacks** on the west side: 10 rows of double-sided bookcases with 1.2 m aisles, plus wall bookcases.
- **Reading area** in the east, with 4 tables and 6 computer desks.
- **Two study rooms** in the north-east, each with a 1 m door.
- **Lounge** in the north-west, with sofas and coffee tables.
- **Plaza** outside: trees, benches, street lamps and a bike rack.
- A ceiling with light panels. The ceiling is one-sided, so the GUI camera can see in from above.

## Quick start (pixi)

The repository root has a `pixi.toml` that installs ROS 2 Lyrical and Gazebo Jetty from RoboStack.
You don't need a system ROS install.

```bash
cd gazebo-library-world      # the cloned repository
pixi run library          # Gazebo only
pixi run library-people   # Gazebo with the animated people
pixi run demo             # Gazebo + demo robot + bridge + map + RViz
pixi run demo-people      # the same with people
pixi run slam             # the demo with slam_toolbox instead of the static map
pixi run teleop           # drive the robot (in a second terminal)
```

To render with the NVIDIA GPU on a hybrid laptop, use `pixi run library-nvidia`.

### Without pixi

```bash
cd library
export GZ_SIM_RESOURCE_PATH=$PWD/models:$GZ_SIM_RESOURCE_PATH
gz sim worlds/library.sdf
```

## ROS 2 package

`library/` is also a ROS 2 package, `gz_library_world`. Copy or link it into a workspace and build it:

```bash
colcon build --packages-select gz_library_world
source install/setup.bash          # also adds the models to GZ_SIM_RESOURCE_PATH
ros2 launch gz_library_world library.launch.py
```

| Launch argument | Default | Meaning |
|---|---|---|
| `world` | `library` | `library` or `library_people` |
| `spawn` | `entrance_hall` | Named location where the robot starts (see `config/locations.yaml`) |
| `robot` | `true` | Spawn the demo robot |
| `slam` | `false` | Run slam_toolbox instead of map_server |
| `map` | `true` | Publish `maps/library.yaml` with map_server (ignored with `slam:=true`) |
| `rviz` | `true` | Start RViz |
| `gui` | `true` | Start the Gazebo GUI (`false` = headless server) |

### Demo robot topics

| ROS 2 topic | Type | Frame |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | |
| `/odom`, `/tf` | `nav_msgs/Odometry`, `tf2_msgs/TFMessage` | `odom` → `base_link` |
| `/scan` | `sensor_msgs/LaserScan` (360 rays, 12 m) | `lidar_link` |
| `/camera/image`, `/camera/depth_image`, `/camera/points`, `/camera/camera_info` | RGB-D camera | `camera_link` |
| `/semantic/labels_map`, `/semantic/colored_map` | Segmentation camera | `camera_link` |
| `/imu` | `sensor_msgs/Imu` | `imu_link` |
| `/clock` | `rosgraph_msgs/Clock` | |
| `/map` | `nav_msgs/OccupancyGrid` | `map` |

The map frame equals the Gazebo world frame. Without SLAM, a static transform `map` → `odom` is published at the
spawn pose.

## Semantic labels

Every model carries a label for the `segmentation` camera sensor (`config/labels.yaml`):

| Id | Class | Id | Class | Id | Class |
|---|---|---|---|---|---|
| 1 | building | 8 | reception_desk | 15 | lamp_post |
| 2 | bookcase | 9 | security_gate | 16 | bike_rack |
| 3 | table | 10 | trash_bin | 17 | tree |
| 4 | chair | 11 | book_cart | 20 | person |
| 5 | sofa | 12 | magazine_rack | 30 | robot |
| 6 | plant | 13 | whiteboard | | |
| 7 | computer_desk | 14 | bench | | |

## Models

![Models](screenshots/models.png)

Every model is an independent Gazebo model with `model.config`, `model.sdf`, `metadata.pbtxt` (Gazebo Fuel),
`meshes/visual.glb` and `thumbnails/1.png`. Its front faces local +y and its origin is on the floor.

- **Visuals:** glTF binary meshes with rounded edges, UVs and embedded PBR textures: albedo,
  roughness/metallic and normal maps. Between 700 and 10,000 triangles per model.
- **Collisions:** simple boxes and cylinders that match the visuals.
- **Physics:** fixed furniture is static. Chairs (5 kg), the office chair (11 kg), the book cart (28 kg) and the
  trash bin (3 kg) are dynamic, so a robot can push them. Their inertia is computed from the collision shapes.

| Model | Description |
|---|---|
| `library_bookcase_double_{a,b,c}` | 0.9 m double-sided bookcase module, 3 book variants |
| `library_bookcase_wall_{a,b,c}` | 0.9 m wall bookcase module, 3 book variants |
| `library_bookcase_low_{a,b}` | 0.9 m low bookcase module (1.7 m tall), 2 book variants |
| `library_reading_table`, `library_study_table` | Oak tables (the reading table has a banker's lamp) |
| `library_chair_{blue,red,green,grey}` | Wooden chairs with upholstered seat (movable) |
| `library_office_chair` | Swivel chair with casters (movable) |
| `library_sofa_{green,red,small_blue}`, `library_coffee_table` | Lounge furniture |
| `library_plant_{large,small}_{1,2}` | Potted plants |
| `library_book_cart` (movable), `library_trash_bin` (movable), `library_magazine_rack` | Props |
| `library_computer_desk`, `library_computer_desk_signed`, `library_reception_desk`, `library_security_gate`, `library_whiteboard` | Fixtures |
| `library_tree_{1,2}`, `library_bench`, `library_lamp_post`, `library_bike_rack` | Plaza |
| `library_building` | Walls, doors, columns, windows, carpets, ceiling, lights and plaza paving |
| `library_demo_robot` | The demo robot |

Spawn any model at runtime:

```bash
gz service -s /world/library/create --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean \
  --timeout 1000 --req 'sdf_filename: "model://library_chair_red", name: "chair_x", pose: {position: {x: 0, y: -5}}'
```

### Building the meshes

The meshes and thumbnails are built from code with Blender (tested with 5.3), and the result is committed in
`assets/`. `assets_src/build_assets.py` reads the dimensions from the generator's catalogue, so the visuals always
match the collisions and the map. `assets_src/textures.py` generates the tileable textures with NumPy.

```bash
BLENDER=/path/to/blender pixi run assets                      # every model, about 15 s
BLENDER=/path/to/blender pixi run assets --only library_bench # only some models
pixi run generate                                             # copies assets/ into models/
```

## Regenerating the world

The models, worlds, map and configuration are generated by `generate_library.py`. You only need it if you change
the code; the generated files are already included.

```bash
pixi run generate          # or: python3 generate_library.py -o .
```

| Option | Default | Meaning |
|---|---|---|
| `-o`, `--out` | `library` | Output folder |
| `--step` | 0.002 | Physics step size (s). The world runs in real time with DART at 2 ms |
| `--band-min`, `--band-max` | 0.02, 0.40 | Height band (m) that is drawn as occupied in the map |
| `--fuel-owner` | | Also write `worlds/fuel/*.sdf`, which include the models from Gazebo Fuel |

## Map

`maps/library.pgm` and `maps/library.yaml` have a resolution of 0.05 m/pixel, and their origin matches the world
frame. Any part that crosses the height band is drawn as occupied, so tables show up as their four legs.
Movable furniture is in the map at its start pose, so if you rebuild the map, it always matches the world.

## Publishing on Gazebo Fuel

1. Create a private token at https://app.gazebosim.org (Settings → Access tokens).
2. Upload the models:

   ```bash
   export FUEL_TOKEN=<token>
   pixi run upload-fuel --dry-run       # list what would be uploaded
   pixi run upload-fuel                 # upload to your user; add -o <org> for an organization
   ```

3. Optionally, write worlds that take every model from Fuel, then upload them from the web app:

   ```bash
   pixi run generate --fuel-owner <your Fuel user>
   ```

Before you publish, set `AUTHOR` and `AUTHOR_EMAIL` at the top of `generate_library.py`, and set the maintainer
in `package.xml`. Then run `pixi run generate` again.

## License

The library is free. Nobody pays to use it, the author earns nothing from it, and you may use it in any project,
including commercial robots, as long as you give credit.

| What | License | File |
|---|---|---|
| Content: models, meshes, textures, thumbnails, worlds, maps, configuration | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `LICENSE-CC-BY-4.0` |
| Code: `generate_library.py`, `assets_src/`, `launch/`, `tools/` | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | `LICENSE` |

Copyright 2026 David Martín Fortea ([GitHub: Davilood](https://github.com/Davilood)).

**How to give credit** when you use or adapt the content, for example in a paper, a README or a video:

> Library world by David Martín Fortea (GitHub: Davilood), licensed under CC BY 4.0.

If you changed it, add "modified" to the line.

### Third-party content

- The people in `library_people.sdf` use the model ["actor" by Mingfei](https://app.gazebosim.org/Mingfei/fuel/models/actor)
  on Gazebo Fuel (CC BY 4.0). It is not modified, and it is downloaded from Fuel when the world starts:
  it is not part of this repository.
- The text on the signed monitor and the whiteboards uses the Inter font, which ships with Blender (SIL Open Font
  License 1.1), turned into geometry.
