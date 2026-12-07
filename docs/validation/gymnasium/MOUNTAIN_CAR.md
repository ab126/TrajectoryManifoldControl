# Continuous Mountain Car system model

`MountainCarContinuous-v0` models a car moving left or right in a
sinusoidal valley. The motor is weaker than the peak slope term in the
velocity update. The car can build momentum by moving away from the flag
before climbing toward it. [Official Gymnasium documentation](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/)

![Native Gymnasium replay of a Mountain Car swing-up reaching the flag](media/mountaincar.gif)

*Native renderer replay of a saved full-campaign quadratic TMC trial, seed
830035. Playback is slowed for illustration.*

## State and control

| Quantity | Representation | Bounds |
|---|---|---|
| Position (p) | Observation index 0 | [−1.2, 0.6] Gym units |
| Velocity (v) | Observation index 1 | [−0.07, 0.07] Gym units per step |
| Motor command (u) | One-element `float32` action array. Positive drives right. | [−1, 1] |

The two-element `float32` observation `[p, v]` is the state used by TMC.
The command is dimensionless. The environment multiplies it by 0.0015 in
the velocity update. [Official Gymnasium documentation](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/)

## Plant dynamics

At every step the plant clips the motor command, updates velocity, and
advances position using the updated velocity.

```text
ū      = clip(u, −1, 1)
v_next = clip(v + 0.0015 ū − 0.0025 cos(3p), −0.07, 0.07)
p_next = clip(p + v_next, −1.2, 0.6)
```

At the left boundary, negative velocity is reset to zero. The implementation
clips position at the right boundary and leaves velocity intact there.
The default goal requires both `p_next ≥ 0.45` and `v_next ≥ 0`.
[Gymnasium 1.4.0 plant source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/classic_control/continuous_mountain_car.py)

## Reset and benchmark scoring

The native reset samples position uniformly in [−0.6, −0.4] and starts
with zero velocity. The native time limit is 999 steps. The environment
adds 100 for reaching the goal and subtracts (0.1u^2) each step.
[Official Gymnasium documentation](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/)

The full TMC benchmark samples position from [−0.65, −0.35] and velocity
from [−0.035, 0.035] in stratified cells. It caps episodes at 200 steps and
uses native goal termination for success. TMC predicts from the learned
state transition and tracks the flag position, with a bounded motor command.
The local LQR baseline uses the analytic plant linearization at the flag.
[Validation policy](GYMNASIUM_VALIDATION.md) · [Task adapter](../../../src/gym_control_tasks.py)
