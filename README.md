# Real-Time-MFR-PINP-Robot-State-Estimation
<table>
  <tr>
    <td><img src="Experimental-Results/Robot-Pic.jpg" width="400"></td>
    <td><img src="Experimental-Results/test-trajectory-mfr-pinp-vs-ekf.png" width="500"></td>
  </tr>
</table>

## Overview

This repository contains the official implementation of the state estimation frameworks presented in:

**Multi-Fidelity Residual Physics-Informed Neural Processes for Real-Time Robotic State Estimation**

📄 **Paper:** https://arxiv.org/pdf/2511.08231

The primary contribution of this work is the **Multi-Fidelity Residual Physics-Informed Neural Process (MFR-PINP)**, a hybrid probabilistic state estimation framework that combines analytical vehicle dynamics, multi-fidelity learning, and uncertainty-aware Neural Processes to achieve accurate and computationally efficient robot state estimation. The framework is designed for real-time deployment on resource-constrained robotic platforms while maintaining calibrated predictive uncertainty.

In addition to MFR-PINP, this repository includes several learned probabilistic state estimation baselines, enabling direct comparison between Neural Process-based estimators, learned filtering approaches, and Gaussian Process state-space models.

The robotic platform utilized throughout this work is the **DevBot 2.0**, a four-wheeled skid-steering robot equipped with:

* Wheel speed encoders
* Adafruit BNO055 9-DOF IMU
* RPLIDAR A2M8 360° lidar
* Intel RealSense D435i RGB-D camera

The image on the left depicts the experimental DevBot 2.0 platform utilized throughout this study. The image on the right illustrates a representative trajectory comparison between ground-truth robot motion, MFR-PINP predictions, and Deep Kalman Filter predictions.

---

## Implemented State Estimators

### Multi-Fidelity Residual Physics-Informed Neural Process (MFR-PINP)

The primary contribution of this repository.

MFR-PINP decomposes the state estimation problem into low-fidelity and high-fidelity components, allowing simplified analytical dynamics models to be corrected through learned residual predictions. This formulation enables improved prediction accuracy while maintaining computational feasibility for real-time deployment.

Key features include:

* Physics-informed motion priors
* Low-fidelity Neural Process prediction
* High-fidelity residual correction learning
* Latent-variable uncertainty estimation
* Online adaptation capability
* Real-time deployment on embedded hardware

**Localization Node**

```bash
ros2 run np_localization odom_localization_mfr_pinp
```

---

### Physics-Informed Attentive Neural Process (PI-AttNP)

A single-fidelity predecessor to MFR-PINP that combines analytical motion priors with Attentive Neural Processes for uncertainty-aware state estimation.

Key features include:

* Attentive Neural Processes
* Physics-informed priors
* Latent-variable uncertainty estimation
* Online continual learning
* Real-time inference

**Localization Node**

```bash
ros2 run np_localization odom_localization_pinp
```

---

### Deep Kalman Filter (DKF)

A learned probabilistic filtering baseline that replaces traditional Kalman Filter transition and measurement models with neural network approximations.

Key features include:

* Learned latent-state dynamics
* Variational inference
* Probabilistic state estimation
* Neural transition and observation models
* Uncertainty propagation

**Localization Node**

```bash
ros2 run dkf_localization odom_localization
```

---

### Deep Gaussian Process State Space Model (DGP-SSM)

A probabilistic state-space baseline utilizing Deep Kernel Learning and Gaussian Processes to model nonlinear robot dynamics.

Key features include:

* Deep Gaussian Processes
* Bayesian state estimation
* Deep kernel learning
* Probabilistic transition modeling
* Uncertainty-aware predictions

**Localization Node**

```bash
ros2 run dgp_ssm_localization odom_localization
```

---

## Sensor Inputs

The implemented estimators utilize combinations of the following onboard sensor measurements:

* Wheel encoder velocities
* IMU measurements
* Velocity estimates
* Pose estimates
* Odometry measurements

These measurements are fused to estimate robot position, velocity, and orientation while simultaneously quantifying predictive uncertainty.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/devin1126/Real-Time-MFR-PINP-Robot-State-Estimation.git
cd Real-Time-MFR-PINP-Robot-State-Estimation
```

Build the ROS2 workspace:

```bash
cd robot_ws
colcon build --symlink-install
source install/setup.bash
```
## Repository Structure

```text
Real-Time-MFR-PINP-Robot-State-Estimation/
│
├── np_localization/
│   ├── MFR-PINP implementation
│   ├── PI-AttNP implementation
│   ├── Neural Process architectures
│   └── ROS2 localization nodes
│
├── dkf_localization/
│   ├── Deep Kalman Filter implementation
│   ├── DKF model architectures
│   └── ROS2 localization node
│
├── dgp_ssm_localization/
│   ├── Deep Gaussian Process State Space Model
│   ├── DGP-SSM architectures
│   └── ROS2 localization node
│
├── Experimental-Results/
│   ├── Trajectory comparisons
│   ├── Performance figures
│   └── Experimental visualizations
│
└── robot_ws/
    Complete ROS2 workspace used for deployment,
    data collection, localization, teleoperation,
    and SLAM experimentation.
```

## Additional ROS2 Packages

While the primary focus of this repository is the collection of localization frameworks, the included ROS2 workspace additionally contains supporting packages developed for the DevBot 2.0 platform, including:

* Robot bring-up and hardware interfacing
* Sensor integration utilities
* Teleoperation tools
* Mapping and SLAM pipelines
* Data collection infrastructure
* Experimental deployment configurations

Most users interested in reproducing the results presented in the paper will only require the localization packages listed above.

---

## Real-Time Performance

All estimators were designed for deployment on edge-computing platforms and have been validated for real-time operation on embedded robotic hardware. The proposed MFR-PINP architecture achieves improved estimation accuracy through multi-fidelity residual learning while maintaining computational efficiency suitable for onboard execution.

---

## Results Summary

Experimental evaluation demonstrates that MFR-PINP consistently improves state estimation performance relative to learned filtering baselines by leveraging:

* Physics-informed motion priors
* Multi-fidelity learning
* Residual correction modeling
* Neural Process uncertainty estimation

The full quantitative analysis, trajectory comparisons, uncertainty calibration results, and computational performance evaluation are provided in the accompanying paper.

**Paper:** https://arxiv.org/pdf/2511.08231

---

## Citation

If you find this repository useful in your research, please cite:

```bibtex
@article{hunter2025mfrpinp,
  title={Multi-Fidelity Residual Physics-Informed Neural Processes for Real-Time Robotic State Estimation},
  author={Hunter, Devin and Enyioha, Chinwendu},
  journal={arXiv preprint arXiv:2511.08231},
  year={2025}
}
```

