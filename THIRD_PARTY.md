# Third-party notices

ExpertGen is released under the MIT License (see `LICENSE`). The components below retain their own terms.

- **IsaacLab / NVIDIA:** AutoMate environment and control files retain their original BSD-3-Clause headers. The Isaac Lab BSD-3-Clause license text is preserved in `LICENSE-IsaacLab`. The framework itself is installed separately from https://github.com/isaac-sim/IsaacLab.
- **AnyTask / RAI Institute:** Environment utilities retain the Robotics and AI Institute / Boston Dynamics AI Institute copyright notices from the supplied source.
- **FastTD3:** The steering learner retains the implementation from the supplied ExpertGen repository, including its distributional critic and mixed exploration noise.
- **Simulation assets:** NVIDIA, Franka, Robotiq, and YCB assets retain their original ownership and license terms. Asset packaging preserves the source paths and includes only dependencies of the released scenes.

The exported priors contain trained tensor weights and inference graphs; the visuomotor training source is not included.
