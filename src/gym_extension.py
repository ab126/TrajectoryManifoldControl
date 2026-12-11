"""Native reset, observation and comparator definitions for extension plants."""

from functools import partial

import numpy as np

from src.gym_control_tasks import ControlTask, identity_chart, identity_embed


def pendulum_reset(plant, coordinates):
    plant.state = np.array(coordinates)
    plant.last_u = None
    return plant._get_obs()


def acrobot_reset(plant, coordinates):
    plant.state[:2] = coordinates
    return plant._get_ob()


def lander_reset(plant, coordinates):
    from gymnasium.envs.box2d.lunar_lander import FPS, LEG_DOWN, SCALE, VIEWPORT_H, VIEWPORT_W

    x, vx = coordinates
    width, height = VIEWPORT_W / (2 * SCALE), VIEWPORT_H / (2 * SCALE)
    delta = width * (1 + x) - plant.lander.position.x
    speed_change = vx * FPS / width - plant.lander.linearVelocity.x
    for body in (plant.lander, *plant.legs):
        body.position = body.position.x + delta, body.position.y
        body.linearVelocity = body.linearVelocity.x + speed_change, body.linearVelocity.y
    pos, vel = plant.lander.position, plant.lander.linearVelocity
    observation = np.array([(pos.x - width) / width, (pos.y - plant.helipad_y - LEG_DOWN / SCALE) / height,
                            vel.x * width / FPS, vel.y * height / FPS, plant.lander.angle,
                            plant.lander.angularVelocity * 20 / FPS, 0, 0], dtype=np.float32)
    plant.prev_shaping = (-100 * np.linalg.norm(observation[:2]) - 100 * np.linalg.norm(observation[2:4])
                          - 100 * abs(observation[4]))
    return observation


def mujoco_state(plant, *, drop=0):
    return np.r_[plant.data.qpos[drop:], plant.data.qvel]


def pusher_state(plant):
    tip = plant.get_body_com("tips_arm")
    obj = plant.get_body_com("object")
    goal = plant.get_body_com("goal")
    return np.r_[plant.data.qpos[:7], plant.data.qvel[:9], tip, obj, goal]


def mujoco_reset(plant, coordinates, *, system, read):
    from scipy.spatial.transform import Rotation

    q, v = plant.data.qpos.copy(), plant.data.qvel.copy()
    x, y = coordinates
    if system in ("doublependulum", "swimmer"):
        if system == "doublependulum":
            q[1:3] = coordinates
        if system == "swimmer":
            q[3:5] = coordinates
    elif system == "pusher":
        q[7:9] = q[9:11] + x * np.array([np.sin(y), np.cos(y)])
    elif system in ("hopper", "halfcheetah"):
        q[2], v[0] = x, y
    elif system == "ant":
        q[3:7] = Rotation.from_euler("xyz", [x, y, 0]).as_quat(scalar_first=True)
    else:
        q[3:7] = Rotation.from_euler("y", x).as_quat(scalar_first=True)
        for joint in ("right_knee", "left_knee"):
            q[plant.model.joint(joint).qposadr[0]] = -y
        # The native model resets lying on the floor. Lift articulated poses
        # only enough to remove floor interpenetration.
        from mujoco import mj_forward
        plant.set_state(q, v)
        mj_forward(plant.model, plant.data)
        depths = [c.dist for c in plant.data.contact if 0 in (c.geom1, c.geom2)]
        q[2] += max(0., -min(depths, default=0.))
    plant.set_state(q, v)
    return read(plant)


def controlled_reference(plant, state, *, desired, action):
    target = state.copy()
    for index, value in desired.items():
        target[index] = value
    return target, np.asarray(action)


def tracking_error(state, reference, *, indices, weights):
    return float(np.linalg.norm((state[list(indices)] - reference[list(indices)]) * weights))


def goal_error(state, info, terminated, *, desired, indices, weights, tolerance):
    reference = np.zeros_like(state)
    for index, value in desired.items():
        reference[index] = value
    return tracking_error(state, reference, indices=indices, weights=weights) <= tolerance


def acrobot_height(state, reference=None):
    c1, s1, c2, s2 = state[:4]
    return float(c1 + c1 * c2 - s1 * s2)


def acrobot_goal(state, info, terminated):
    return terminated and acrobot_height(state) < -1.


def pusher_distance(state, reference=None):
    return float(np.linalg.norm(state[19:21] - state[22:24]))


def pusher_goal(state, info, terminated):
    return pusher_distance(state) <= .06


def pusher_reference(plant, state):
    target = state.copy()
    target[16:19] = target[22:25]
    target[19:22] = target[22:25]
    target[7:16] = 0
    return target, np.zeros(7)


def baseline(plant, step, state, *, system):
    if system == "pendulum":
        angle, speed = np.arctan2(state[1], state[0]), state[2]
        energy = .5 * speed**2 / 3 + 5 * (np.cos(angle) - 1)
        torque = -11 * angle - 3 * speed if abs(angle) < .4 and abs(speed) < 2.5 else -3 * energy * speed
        return [np.clip(torque, -2, 2)]
    if system == "acrobot":
        # Select the torque that increases the native mechanical energy.
        speed = state[5]
        return int(2 if speed >= 0 else 0)
    if system == "lander":
        from gymnasium.envs.box2d.lunar_lander import heuristic
        return heuristic(plant, state)
    if system == "pusher":
        from mujoco import mj_jacBody
        tip, obj, goal = state[16:19], state[19:22], state[22:25]
        direction = goal - obj
        direction[2] = 0
        direction /= max(1e-8, np.linalg.norm(direction))
        behind = obj - .075 * direction
        if np.linalg.norm(tip - behind) < .075 and (tip - obj) @ direction < .02:
            behind = obj + .05 * direction
        jacobian = np.zeros((3, plant.model.nv))
        mj_jacBody(plant.model, plant.data, jacobian, None, plant.model.body("tips_arm").id)
        return 12 * jacobian[:, :7].T @ (behind - tip) - .3 * state[7:14]
    if system == "swimmer":
        phase = .120 * step
        return [.139 * np.sin(phase), .139 * np.sin(phase + 1.328) + .0049]
    if system == "hopper":
        phase = 4.759 * plant.dt * step
        return [-1.7 * plant.data.qpos[2] + .249 * np.sin(phase),
                .030 + .249 * np.cos(phase - 2.090), .4 - .4 * np.sin(phase)]
    if system == "halfcheetah":
        phase = 21.536 * plant.dt * step
        lag, rear_phase = -.343, 2.066
        offsets = np.array([0, lag, 2 * lag, rear_phase, rear_phase + lag, rear_phase + 2 * lag])
        return .532 * np.sin(phase + offsets)
    if system == "ant":
        phase = 16.453 * plant.dt * step + 1.607
        hips = np.sin(phase + np.array([0., np.pi, 0., np.pi]))
        ankles = .55 * np.array([1., -1., -1., 1.])
        return np.stack((.184 * hips, ankles), axis=-1).flatten()
    # Staged joint targets use the lower legs to get feet under the torso,
    # then extend the knees as the torso rises.
    target = np.zeros(plant.model.nu)
    for actuator, joint_id in enumerate(plant.model.actuator_trnid[:, 0]):
        joint = plant.model.joint(int(joint_id))
        if "knee" in joint.name:
            target[actuator] = -.9 if step < 30 else -.1
        if "hip_y" in joint.name:
            target[actuator] = -.9 if step < 30 else -.15
    joint_ids = plant.model.actuator_trnid[:, 0]
    return 1.4 * (target - plant.data.qpos[plant.model.jnt_qposadr[joint_ids]]) - .12 * plant.data.qvel[
        plant.model.jnt_dofadr[joint_ids]]


def double_lqr(plant, target):
    def advance(state, action):
        plant.set_state(state[:3], state[3:])
        plant.data.qacc_warmstart[:] = 0
        plant.do_simulation(action, plant.frame_skip)
        return np.r_[plant.data.qpos, plant.data.qvel]

    eps = 1e-6
    u = np.zeros(1)
    a = np.column_stack([(advance(target + offset, u) - advance(target - offset, u)) / (2 * eps)
                         for offset in eps * np.eye(6)])
    b = ((advance(target, u + eps) - advance(target, u - eps)) / (2 * eps))[:, None]
    return a, b, np.diag([1., 20., 20., .2, .5, .5]), np.array([[.15]]), lambda state: state - target


def extension_tasks(Task, ErrorMetric):
    def task(name, env, labels, bounds, dim, desired, action, tolerance, steps, dwell, reset,
             *, read=None, compare=None, tracking=None, goal=None, reference=None, packages=(), weights=None):
        keys = tuple(desired)
        scales = np.ones(len(keys)) if weights is None else np.asarray(weights)
        metric = tracking or partial(tracking_error, indices=keys, weights=scales)
        description = ("Native tip clearance above one link length" if name == "acrobot" else
                       f"Target error at most {tolerance:g} for {dwell} consecutive samples")
        criterion = goal or partial(goal_error, desired=desired, indices=keys, weights=scales, tolerance=tolerance)
        target = reference or partial(controlled_reference, desired=desired, action=action)
        control = ControlTask(labels, bounds, reset, target, identity_chart, identity_embed,
                              (.15,) * dim, double_lqr if name == "doublependulum" else None)
        cost = np.zeros(dim)
        cost[list(keys)] = scales**2
        return Task(
            env, tuple(cost), lambda env, state: target(env.unwrapped, state)[0], metric,
            "Negative tip height (link lengths)" if name == "acrobot" else
            "Object-to-goal distance (m)" if name == "pusher" else "Weighted target error",
            criterion, description,
            dwell, steps, (ErrorMetric("Control state error (coordinate units)", lambda x: x),),
            tolerance, control=control, predicted_goal=lambda x, ref: metric(x, ref) <= tolerance,
            extra_packages=packages, plant_state=read,
            comparator=partial(baseline, system=name) if compare else None,
            comparator_label=compare or "Local LQR",
        )

    def mujoco(name, env, labels, bounds, dim, desired, action, tolerance, steps, dwell, *,
               drop=0, read=None, **extra):
        read = read or partial(mujoco_state, drop=drop)
        return task(name, env, labels, bounds, dim, desired, action, tolerance, steps, dwell,
                    partial(mujoco_reset, system=name, read=read), read=read, packages=("mujoco",), **extra)

    return {
        "pendulum": task("pendulum", "Pendulum-v1", ("Angle (rad)", "Angular speed (rad/s)"),
                         ((-np.pi, np.pi), (-3., 3.)), 3, {0: 1, 1: 0, 2: 0}, [0], .20, 200, 8,
                         pendulum_reset, compare="Energy shaping and local feedback", weights=[1, 1, .15]),
        "acrobot": task("acrobot", "Acrobot-v1", ("Shoulder angle (rad)", "Elbow angle (rad)"),
                        ((-.8, .8), (-.8, .8)), 6, {0: -1, 1: 0, 2: 1, 3: 0}, [0], -1, 250, 1,
                        acrobot_reset, compare="Discrete energy pumping", tracking=acrobot_height,
                        goal=acrobot_goal),
        "lander": task("lander", "LunarLanderContinuous-v3", ("Normalized lateral position", "Normalized horizontal speed"),
                       ((-.25, .25), (-.25, .25)), 8,
                       {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 1, 7: 1}, [0, 0], .24, 350, 8,
                       lander_reset, compare="Gymnasium landing heuristic", packages=("Box2D",)),
        "doublependulum": mujoco("doublependulum", "InvertedDoublePendulum-v5",
                                 ("First pole angle (rad)", "Relative second pole angle (rad)"),
                                 ((-.11, .11), (-.12, .12)), 6, dict.fromkeys(range(6), 0),
                                 [0], .16, 180, 20, weights=[.1, 1, 1, .1, .2, .2]),
        "pusher": mujoco("pusher", "Pusher-v5", ("Goal distance (m)", "Bearing (rad)"),
                         ((.14, .26), (2.3, 3.7)), 25, dict.fromkeys(range(16, 21), 0), [0] * 7,
                         .06, 100, 5, read=pusher_state, compare="Staged Jacobian-transpose feedback",
                         tracking=pusher_distance, goal=pusher_goal, reference=pusher_reference),
        "swimmer": mujoco("swimmer", "Swimmer-v5", ("First joint angle (rad)", "Second joint angle (rad)"),
                          ((-.4, .4), (-.4, .4)), 8, {3: .12}, [0] * 2, .10, 160, 16,
                          drop=2, compare="Traveling-wave joint input"),
        "hopper": mujoco("hopper", "Hopper-v5", ("Torso pitch (rad)", "Forward speed (m/s)"),
                         ((-.09, .09), (-.15, .55)), 11, {0: 1.15, 1: 0, 5: .9}, [0] * 3, .37, 160, 12,
                         drop=1, compare="Phase-based hopping feedback", weights=[1., 2., 1.]),
        "halfcheetah": mujoco("halfcheetah", "HalfCheetah-v5", ("Torso pitch (rad)", "Forward speed (m/s)"),
                              ((-.12, .12), (-.25, .75)), 17, {1: 0., 8: 1.5}, [0] * 6, .85, 180, 12,
                              drop=1, compare="Periodic joint input"),
        "ant": mujoco("ant", "Ant-v5", ("Torso roll (rad)", "Torso pitch (rad)"),
                      ((-.16, .16), (-.16, .16)), 27, {0: .65, 1: 1, 2: 0, 3: 0, 4: 0, 13: .6},
                      [0] * 8, .43, 180, 12, drop=2, compare="Alternating joint-space gait"),
        "humanoidstandup": mujoco("humanoidstandup", "HumanoidStandup-v5",
                                  ("Initial trunk pitch (rad)", "Initial knee flexion (rad)"),
                                  ((-.13, .13), (.13, .65)), 45, {0: 1.25, 1: 1., 2: 0., 3: 0., 4: 0.},
                                  [0] * 17, .33, 200, 10, drop=2, compare="Staged posture feedback"),
    }
