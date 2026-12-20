# Library world for Gazebo

A free public library world for **Gazebo Jetty** and **ROS 2 Lyrical**, for testing robot navigation, SLAM and
perception.

![Overview](library/screenshots/overview.jpg)

| ![Stacks](library/screenshots/aisle.jpg) | ![Reading area with people](library/screenshots/reading_area.jpg) |
|---|---|

- 37 textured models: bookcases with about 12,000 books, tables, chairs, sofas, plants, and a plaza with trees.
- A world with animated people walking and talking.
- A matching occupancy map for Nav2, named locations and semantic labels for segmentation cameras.
- A small demo robot (lidar, RGB-D camera, segmentation camera, IMU) to try it right away.

## Quick start

You need [pixi](https://pixi.prefix.dev), which installs ROS 2 Lyrical and Gazebo Jetty for this folder only.
If you don't have it yet, install it and open a new terminal:

```bash
curl -fsSL https://pixi.prefix.dev/install.sh | sh
```

Then:

```bash
git clone https://github.com/Davilood/gazebo-library-world.git
cd gazebo-library-world
pixi run library          # the world in Gazebo
pixi run library-people   # the world with people
pixi run demo             # Gazebo + demo robot + map + RViz
pixi run teleop           # drive the robot with the keyboard (second terminal)
```

Everything else (the ROS 2 package, the models, the map) is in
[library/README.md](library/README.md).

## License

Free for any use, including commercial, if you give credit. See [LICENSE.md](LICENSE.md).

> Library world by David Martín Fortea (GitHub: Davilood), licensed under CC BY 4.0.
