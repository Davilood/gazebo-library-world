# SPDX-FileCopyrightText: 2026 David Martín Fortea
# SPDX-License-Identifier: Apache-2.0
"""Library world for Gazebo Jetty + ROS 2 Lyrical.

  ros2 launch gz_library_world library.launch.py                 # world + demo robot + RViz
  ros2 launch gz_library_world library.launch.py world:=library_people
  ros2 launch gz_library_world library.launch.py spawn:=aisle_3_north
  ros2 launch gz_library_world library.launch.py slam:=true      # build the map with slam_toolbox
  ros2 launch gz_library_world library.launch.py robot:=false    # only the world

It also runs straight from the source tree, without colcon:
  ros2 launch <path>/library/launch/library.launch.py

Arguments:
  world  library | library_people (the same world with animated people)
  robot  spawn the demo robot (true)
  spawn  named location from config/locations.yaml where the robot starts (entrance_hall)
  rviz   start RViz (true)
  gui    start the Gazebo GUI (true); false = headless server
  map    serve maps/library.yaml on /map, with map -> odom set to the spawn pose (true)
  slam   run slam_toolbox instead of the static map (false)
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Works from the source tree and from the installed share/ folder: both have the launch/ folder
# next to worlds/, models/, maps/, config/ and rviz/.
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROBOT_NAME = "robot"


def truthy(context, name):
    return LaunchConfiguration(name).perform(context).lower() in ("1", "true", "yes", "on")


def setup(context):
    world = LaunchConfiguration("world").perform(context)
    world_file = os.path.join(BASE, "worlds", f"{world}.sdf")
    if not os.path.isfile(world_file):
        raise RuntimeError(f"Unknown world '{world}': {world_file} does not exist")

    with open(os.path.join(BASE, "config", "locations.yaml")) as f:
        locations = yaml.safe_load(f)["locations"]
    spawn = LaunchConfiguration("spawn").perform(context)
    if spawn not in locations:
        raise RuntimeError(f"Unknown location '{spawn}'. Valid: {', '.join(locations)}")
    pose = locations[spawn]
    x, y, yaw = (str(float(pose[k])) for k in ("x", "y", "yaw"))

    gz_args = f"-r {'' if truthy(context, 'gui') else '-s '}{world_file}"
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items()),
    ]

    if truthy(context, "robot"):
        robot_sdf = os.path.join(BASE, "models", "library_demo_robot", "model.sdf")
        actions += [
            Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-world", world, "-name", ROBOT_NAME, "-file", robot_sdf,
                            "-x", x, "-y", y, "-z", "0.01", "-Y", yaw]),
            Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                 parameters=[{"config_file": os.path.join(BASE, "config", "bridge.yaml"),
                              "use_sim_time": True}]),
        ]
        # sensor frames (they match <gz_frame_id> in the robot's model.sdf)
        for child, (sx, sy, sz) in (("lidar_link", (0, 0, 0.21)), ("camera_link", (0.18, 0, 0.13)),
                                    ("imu_link", (0, 0, 0.11))):
            actions.append(Node(
                package="tf2_ros", executable="static_transform_publisher", name=f"tf_{child}",
                arguments=["--x", str(sx), "--y", str(sy), "--z", str(sz),
                           "--frame-id", "base_link", "--child-frame-id", child],
                parameters=[{"use_sim_time": True}]))

        if truthy(context, "slam"):
            actions.append(IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory("slam_toolbox"), "launch", "online_async_launch.py")),
                launch_arguments={"use_sim_time": "true",
                                  "slam_params_file": os.path.join(BASE, "config", "slam_toolbox.yaml")
                                  }.items()))
        elif truthy(context, "map"):
            # The odometry starts at the spawn pose, so map -> odom is that pose
            # (the map frame is the Gazebo world frame).
            actions += [
                Node(package="tf2_ros", executable="static_transform_publisher", name="tf_map_odom",
                     arguments=["--x", x, "--y", y, "--yaw", yaw, "--frame-id", "map", "--child-frame-id", "odom"],
                     parameters=[{"use_sim_time": True}]),
                Node(package="nav2_map_server", executable="map_server", name="map_server", output="screen",
                     parameters=[{"yaml_filename": os.path.join(BASE, "maps", "library.yaml"),
                                  "use_sim_time": True}]),
                Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                     name="lifecycle_manager_map", output="screen",
                     parameters=[{"use_sim_time": True, "autostart": True, "node_names": ["map_server"]}]),
            ]

        if truthy(context, "rviz"):
            actions.append(Node(package="rviz2", executable="rviz2", output="log",
                                arguments=["-d", os.path.join(BASE, "rviz", "library.rviz")],
                                parameters=[{"use_sim_time": True}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="library",
                              description="library | library_people"),
        DeclareLaunchArgument("robot", default_value="true", description="Spawn the demo robot"),
        DeclareLaunchArgument("spawn", default_value="entrance_hall",
                              description="Named location (config/locations.yaml) where the robot starts"),
        DeclareLaunchArgument("rviz", default_value="true", description="Start RViz"),
        DeclareLaunchArgument("gui", default_value="true", description="Start the Gazebo GUI"),
        DeclareLaunchArgument("map", default_value="true", description="Serve the occupancy map on /map"),
        DeclareLaunchArgument("slam", default_value="false", description="Run slam_toolbox instead of the map"),
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.join(BASE, "models")),
        OpaqueFunction(function=setup),
    ])
