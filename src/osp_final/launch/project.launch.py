import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node


def generate_launch_description():

    # 1. 패키지 경로
    osp_share = get_package_share_directory('osp_final')
    tb4_share = get_package_share_directory('turtlebot4_navigation')

    config = os.path.join(
        osp_share,
        'config',
        'params.yaml'
    )

    # 2. 실행 옵션
    use_navigation = LaunchConfiguration('use_navigation')
    use_rviz = LaunchConfiguration('use_rviz')
    use_sim_time = LaunchConfiguration('use_sim_time')

    launch_arguments = [
        DeclareLaunchArgument(
            'use_navigation',
            default_value='true'
        ),
        DeclareLaunchArgument(
            'use_rviz',
            default_value='true'
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false'
        ),
    ]

    # 3. SLAM Toolbox
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                tb4_share,
                'launch',
                'slam.launch.py'
            )
        ),
        launch_arguments={
            'sync': 'false',
            'use_sim_time': use_sim_time,
        }.items(),
        condition=IfCondition(use_navigation)
    )

    # 4. Nav2
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                tb4_share,
                'launch',
                'nav2.launch.py'
            )
        ),
        launch_arguments={
            'use_sim_time': use_sim_time,
        }.items(),
        condition=IfCondition(use_navigation)
    )

    # 5. 기존 OSP 노드
    names = (
        'aruco_detector_node',
        'marker_localizer_node',
        'exploration_node',
        'result_manager_node',
    )

    osp_nodes = [
        Node(
            package='osp_final',
            executable=name,
            name=name,
            output='screen',
            parameters=[config]
        )
        for name in names
    ]

    # 6. RViz2
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time
        }],
        condition=IfCondition(use_rviz)
    )

    # 7. 전체 실행
    return LaunchDescription([
        *launch_arguments,
        slam,
        nav2,
        *osp_nodes,
        rviz,
    ])
