import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'osp_final'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='osp team',
    maintainer_email='example@example.com',
    description='OSP autonomous exploration and ArUco marker project',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={'console_scripts': [
        'aruco_detector_node = osp_final.aruco_detector_node:main',
        'marker_localizer_node = osp_final.marker_localizer_node:main',
        'exploration_node = osp_final.exploration_node:main',
        'result_manager_node = osp_final.result_manager_node:main',
    ]},
)
