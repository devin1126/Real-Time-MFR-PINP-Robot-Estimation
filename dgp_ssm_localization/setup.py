from setuptools import find_packages, setup

package_name = 'dgp_ssm_localization'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='devin1126',
    maintainer_email='devin.hunter2017@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'odom_localization_node = dgp_ssm_localization.odom_localization:main',
            'odom_localization_measurement_node = dgp_ssm_localization.odom_localization_measurement:main',
        ],
    },
)
