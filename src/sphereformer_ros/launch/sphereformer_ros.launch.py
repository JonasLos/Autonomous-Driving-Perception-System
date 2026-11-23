from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    # SphereFormer segments the ring_filter-downsampled cloud. ring_filter reads raw_topic and
    # publishes input_topic; SphereFormer subscribes to input_topic. With use_ring_filter:=false
    # something else must publish input_topic (e.g. a ring_filter on the host).
    # The docker-compose sphereformer_node service starts the same pair without this file.
    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument(
            "use_ring_filter",
            default_value="false",
            description="Start points_downsampler ring_filter node (requires points_downsampler to be built)",
        ),
        DeclareLaunchArgument(
            "raw_topic",
            default_value="/lidar_tc/velodyne_points",
            description="Full-resolution PointCloud2 that ring_filter downsamples.",
        ),
        DeclareLaunchArgument(
            "input_topic",
            default_value="/lidar_tc/velodyne_points/downsampled",
            description="Downsampled PointCloud2: ring_filter's output and SphereFormer's input.",
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="false",
            description="Use /clock instead of wall time (set true for bag replay)",
        ),
        Node(
            package='sphereformer_ros',
            executable='sphereformer_ros',
            name='sphereformer',
            output='screen',
            parameters=[
                {
                    'input_topic': LaunchConfiguration('input_topic'),
                    'use_sim_time': use_sim_time,
                }
            ]
        ),
        Node(
            package='points_downsampler',
            executable='ring_filter',
            name='ring_filter',
            output='screen',
            condition=IfCondition(LaunchConfiguration("use_ring_filter")),
            parameters=[
                {
                    'points_topic': LaunchConfiguration('raw_topic'),
                    'output_topic': LaunchConfiguration('input_topic'),
                    'output_log': False,
                    # ring_filter declares this as a double; an int override is rejected.
                    'measurement_range': 100.0,
                    'use_sim_time': use_sim_time,
                }
            ]
        ),
    ])
