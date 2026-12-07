# Reacher system model

`Reacher-v5` is a planar two-link arm simulated in MuJoCo. Two joint motors
move its fingertip toward a stationary target selected at reset. The plant
integrates coupled rigid-body dynamics. TMC learns a discrete transition
from sampled states and commands. [Official Gymnasium documentation](https://gymnasium.farama.org/environments/mujoco/reacher/)

![Native Gymnasium replay of the Reacher arm moving its fingertip to the target](media/reacher.gif)

*Native renderer replay of a saved full-campaign quadratic TMC trial, seed
830025. Playback is slowed for illustration.*

## Physical state and control

The moving arm has two angles `q₁, q₂` and their angular velocities.
The shoulder angle is relative to the base, and the elbow angle is relative
to the first link. MuJoCo also represents the target through two slide joints.
The target stays fixed during the default task.
[Official Gymnasium documentation](https://gymnasium.farama.org/environments/mujoco/reacher/) · [Gymnasium 1.4.0 model XML](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/reacher.xml)

| Quantity | Representation | Limits in the default model |
|---|---|---|
| Motor controls | Two-element `float32` array, shoulder then elbow | [−1, 1] per motor. The XML specifies gear 200 for each motor. |
| Shoulder hinge | `joint0`, radians | No joint stop |
| Elbow hinge | `joint1`, radians | MuJoCo joint limits of −3 and +3 |
| Target coordinates | Two unactuated slide joints, metres | XML slide ranges [−0.27, 0.27] per axis. The default reset samples inside a disk of radius 0.2 m. |

The action bounds apply to the motor commands. The plant integrates with
RK4 at 0.01 s per physics step and holds each command for two steps, so
one Gymnasium step is 0.02 s in the benchmark.
[Gymnasium 1.4.0 model XML](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/reacher.xml) · [Gymnasium 1.4.0 environment source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/reacher_v5.py)

## Observation and fingertip kinematics

The TMC model consumes Gymnasium’s 10-element `float64` observation, which
the fit converts to `float32`. The API declares an unbounded observation Box,
while the sine and cosine entries are intrinsically in [−1, 1]. The index
ranges below use zero-based indexing.
[Official Gymnasium documentation](https://gymnasium.farama.org/environments/mujoco/reacher/) · [Study runner](../../../scripts/gymnasium_study.py)

| Indices | Observation | Units |
|---|---|---|
| 0–1 | Cosines of shoulder and elbow angles | Unitless |
| 2–3 | Sines of shoulder and elbow angles | Unitless |
| 4–5 | Target position in the plane | m |
| 6–7 | Shoulder and elbow angular velocities | rad/s |
| 8–9 | Fingertip position minus target position | m |

The shoulder-to-elbow distance is 0.10 m and the elbow-to-fingertip distance
is 0.11 m. For angles `q₁, q₂`, fingertip XY is the sum of a 0.10 m vector
at angle `q₁` and a 0.11 m vector at angle `q₁ + q₂`. Those kinematics
produce the fingertip quantities in the state. MuJoCo’s dynamics determine
how the angles change under the motor commands.
[Gymnasium 1.4.0 model XML](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/reacher.xml) · [Task adapter](../../../src/gym_control_tasks.py)

## Reset and benchmark scoring

The default reset starts with hinge angles within ±0.1 rad and angular
velocities within ±0.005 rad/s. Native reward is minus the post-action
fingertip distance in metres minus 0.1 times the squared norm of the command.
Gymnasium truncates at 50 steps with no native goal termination.
[Official Gymnasium documentation](https://gymnasium.farama.org/environments/mujoco/reacher/)

The full benchmark samples both initial angles in [−π, π] and keeps
the native reset target and angular velocities. This sweep can initialize
the elbow slightly beyond its XML joint limit. A trial succeeds when
the fingertip stays within 2 cm for five consecutive post-action samples.
TMC uses the learned dynamics with fingertip-to-target tracking weights.
The local LQR baseline linearizes the simulator near a target-specific
inverse-kinematics pose.
[Validation policy](GYMNASIUM_VALIDATION.md) · [Task adapter](../../../src/gym_control_tasks.py)
