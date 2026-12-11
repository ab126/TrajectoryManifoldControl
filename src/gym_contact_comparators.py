"""Native physics comparators for the contact-rich Gymnasium tasks."""

import numpy as np


PUSHER_WAYPOINTS = (
    # Approach height, palm offset, skew, palm height offset, overshoot, gain, orientation weighting.
    (.151, .067, .275, -.005, .051, 19., .162),
    (.157, .075, .056, -.010, -.016, 29., .072),
    (.099, .031, .429, .013, -.003, 27., .107),
    (.231, .032, -.201, -.004, 0., 27., .060),
    (.113, .047, .260, -.009, .004, 38., .130),
    (.078, .041, .110, .003, -.026, 52., .055),
)


def pusher_plan(plant, object_position, goal_position):
    """Evaluate staged inverse-kinematics policies on private native states."""
    import mujoco
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.optimize import least_squares

    model = plant.model
    copy = mujoco.MjData(model)
    palm = model.body("tips_arm").id
    obj = model.body("object").id
    bounds = model.jnt_range[:7].T.copy()
    bounds[0] += 1e-5
    bounds[1] -= 1e-5
    direction = goal_position - object_position
    direction[2] = 0.
    direction /= np.linalg.norm(direction)
    lateral = np.cross([0., 0., 1.], direction)

    best_error = np.inf
    best_plan = None
    for height, offset, skew, palm_height, overshoot, gain, alignment in PUSHER_WAYPOINTS:
        heading = np.cos(skew) * direction + np.sin(skew) * lateral
        desired_palm_y = np.cross([0., 0., 1.], heading)
        behind = object_position - offset * heading + [0, 0, palm_height]
        destination = goal_position + overshoot * direction
        destination[2] = behind[2]

        def error(q, target):
            copy.qpos[:7] = q
            mujoco.mj_kinematics(model, copy)
            rotation = copy.xmat[palm].reshape(3, 3)
            return np.r_[copy.xpos[palm] - target, alignment * (rotation[:, 1] - desired_palm_y),
                         .025 * (rotation[:, 2] - [0, 0, 1]), .002 * q]

        q = plant.data.qpos[:7].copy()
        points = [behind + [0, 0, height], *np.linspace(behind, destination, 12)]
        waypoints = []
        for point in points:
            q = least_squares(error, np.clip(q, *bounds), args=(point,), bounds=bounds, max_nfev=24).x
            waypoints.append(q)
        mujoco.mj_copyData(copy, model, plant.data)
        errors = []
        for step in range(100):
            copy.ctrl[:] = pusher_torque(copy, waypoints, gain, step)
            mujoco.mj_step(model, copy, nstep=plant.frame_skip)
            # Match MuJoCoEnv.do_simulation's post-step update.
            mujoco.mj_rnePostConstraint(model, copy)
            errors.append(np.linalg.norm(copy.xpos[obj, :2] - goal_position[:2]))
        score = sliding_window_view(errors, 5).max(axis=1).min()
        if score < best_error:
            best_error = score
            best_plan = waypoints, gain
    return best_plan


def pusher_torque(data, waypoints, gain, step):
    phase = 0 if step < 30 else 1 if step < 45 else min(len(waypoints) - 1, 2 + (step - 45) // 4)
    u = gain * (waypoints[phase] - data.qpos[:7]) - 2.8 * data.qvel[:7] + data.qfrc_bias[:7]
    return np.clip(u, -2., 2.).astype(np.float32)


def pusher_comparator(plant, step, state):
    if step == 0:
        plant.benchmark_push_plan = pusher_plan(plant, state[19:22], state[22:25])
    waypoints, gain = plant.benchmark_push_plan
    return pusher_torque(plant.data, waypoints, gain, step)


def standup_vertical(state):
    """World vertical component of the torso's native negative x axis."""
    w, x, y, z = np.moveaxis(np.asarray(state)[..., 1:5], -1, 0)
    return 2 * (w * y - x * z)


def standup_tracking(state, reference=None):
    """Worst normalized shortfall in the minimum height and uprightness requirements."""
    return float(max(0., (1.05 - state[0]) / .13, (.88 - standup_vertical(state)) / .12))


def standup_goal(state, info, terminated):
    return standup_tracking(state) == 0.


def standup_comparator(plant, step, state):
    if step == 0:
        from mujoco import MjData, mj_getState, mj_stateSize, mjtState
        from mujoco.rollout import rollout
        from numpy.lib.stride_tricks import sliding_window_view

        model = plant.model
        spec = mjtState.mjSTATE_FULLPHYSICS
        initial = np.empty(mj_stateSize(model, spec))
        mj_getState(model, plant.data, initial, spec)
        actions = np.repeat(np.asarray(STANDUP_KNOTS, dtype=np.float32), 15 * plant.frame_skip, axis=1)
        predictions, _ = rollout(model, MjData(model), initial, actions,
                                 initial_warmstart=plant.data.qacc_warmstart)
        states = predictions[:, plant.frame_skip-1::plant.frame_skip, 3:]
        shortfall = np.maximum((1.05 - states[..., 0]) / .13, (.88 - standup_vertical(states)) / .12)
        score = sliding_window_view(shortfall, 10, axis=-1).max(axis=-1).min(axis=-1)
        plant.benchmark_standup_plan = int(np.argmin(score))
    return STANDUP_KNOTS[plant.benchmark_standup_plan][min(step // 15, 9)]


# Native rollout CEM on development seeds 915000 and 915001. One knot per 15 steps.
STANDUP_KNOTS = (
    (
        (-0.20575829, -0.19799142, 0.11524155, 0.18904298, 0.14569423, 0.13460338, 0.21354844, 0.20303258, 0.05459558, 0.03248661, 0.16290888, 0.12244319, 0.08975050, -0.24640589, -0.24617247, -0.09947134, -0.16242334),
        (-0.11827189, 0.06756621, 0.16044039, -0.04723613, -0.03856571, -0.38342989, 0.15926134, 0.00965035, -0.02791117, -0.33279965, 0.12030810, -0.18437353, 0.18056153, -0.13934079, 0.16136304, 0.01313837, 0.02842730),
        (-0.28495032, -0.04328659, 0.20847346, 0.32521721, -0.10066075, -0.30593247, -0.30841457, 0.37607171, -0.12278739, -0.19184514, -0.30328484, -0.23991238, -0.00077800, -0.07836814, 0.27296180, 0.04122631, 0.17513938),
        (-0.21764563, 0.01739254, 0.27562430, -0.13024081, 0.12645119, 0.22220179, 0.40000000, -0.24888379, 0.29725870, 0.08782156, 0.37064269, 0.03040222, 0.07328893, -0.17373551, -0.17591090, 0.03234323, -0.22776170),
        (0.12164345, 0.09660690, -0.25564972, -0.26599201, 0.04341629, 0.36915823, 0.35623589, -0.32066561, -0.07643977, 0.40000000, 0.40000000, 0.11075511, 0.02400874, -0.10625156, -0.21008966, 0.10832179, -0.04216366),
        (-0.07462676, -0.14412979, -0.16931558, -0.01362404, 0.02422079, -0.00637110, 0.26111109, 0.04131132, 0.06977052, -0.05970878, 0.29831906, 0.07095288, -0.09982752, -0.31939461, -0.23450424, 0.08357427, -0.26178243),
        (0.02436076, -0.04274649, -0.06245923, 0.14798406, -0.11858590, 0.12732230, 0.00354039, 0.00700189, -0.12599290, 0.17610678, -0.07282868, -0.12580076, 0.07633413, -0.15218047, 0.00130972, 0.18596694, 0.00531199),
        (0.24229469, 0.23538326, -0.22328412, -0.03805337, -0.14083858, -0.12621220, 0.29421537, -0.32455643, 0.03732990, -0.11517362, 0.11329162, 0.06514328, 0.10687670, 0.11904863, -0.07374887, 0.16492875, 0.05493603),
        (0.05102457, 0.20442570, -0.11792761, 0.10726452, -0.07904612, -0.02915972, 0.09597663, -0.02591237, -0.22460884, 0.14110545, 0.16620842, 0.27491164, -0.22281477, 0.18951729, -0.24144101, -0.05713121, 0.08811618),
        (-0.31040863, 0.03933617, 0.01324518, -0.04441185, -0.31465494, 0.32254024, 0.12553428, 0.04750298, -0.34134878, 0.17802945, 0.21203771, -0.01823921, -0.01665843, -0.10422689, 0.30431270, -0.17656452, -0.04519409),
    ),
    (
        (0.06769726, -0.20840159, 0.10876988, 0.14516570, 0.16033389, 0.19608006, 0.24172029, 0.15074641, 0.40000000, 0.34655028, 0.24180740, 0.15494554, 0.01752899, -0.40000000, 0.00089866, 0.00804567, -0.14764839),
        (-0.11512617, 0.17951063, 0.03516126, 0.18507915, 0.09797595, -0.35737563, 0.14282331, 0.01890760, -0.16001184, -0.29175002, 0.13501308, -0.13588393, 0.30917460, 0.09799693, 0.27356641, 0.01995389, 0.11530876),
        (-0.40000000, 0.05558305, -0.03816698, 0.19216865, -0.27039817, -0.37120866, -0.31978809, 0.24457821, -0.32349640, -0.36047543, -0.23257504, -0.20011797, -0.27810784, -0.12749735, 0.27796850, -0.22246374, 0.12909536),
        (-0.36645697, -0.05286205, 0.17063519, 0.03529545, 0.37575357, 0.02169480, 0.40000000, 0.05473740, 0.16355776, 0.01572561, 0.40000000, 0.20440067, 0.30603133, -0.17826402, -0.27694328, -0.03882220, -0.20305547),
        (0.32562973, -0.20112599, -0.25033043, -0.25192355, -0.07339407, 0.30122518, 0.10756448, -0.40000000, 0.02779274, 0.31209462, 0.20197376, -0.06726333, 0.19724637, -0.18955782, 0.01676461, 0.04935042, -0.09994550),
        (0.03269536, -0.13923461, 0.02325747, 0.06199483, 0.20801472, 0.04738731, 0.19560627, 0.07804999, 0.12953869, 0.00973536, 0.24815138, 0.20160693, 0.05438050, -0.18098433, 0.09549423, 0.14092488, -0.19976069),
        (-0.20112219, 0.14897866, 0.22820628, 0.21590020, 0.40000000, 0.03571057, 0.27822349, 0.09028527, -0.20510706, 0.13053979, -0.16401324, 0.17161109, 0.01121295, -0.40000000, 0.06966177, 0.05546247, -0.15263230),
        (0.30245673, 0.27945727, -0.11298428, -0.10679268, -0.17310224, 0.06542638, 0.09465553, -0.27310730, 0.10201817, -0.05375212, 0.19747281, 0.20586376, 0.24635701, 0.19713579, -0.14887881, 0.14001616, 0.22316348),
        (-0.18720849, 0.14932832, -0.05413041, 0.20605062, -0.17693291, 0.03462949, -0.13852120, 0.09969492, -0.15813533, 0.24932945, 0.00815778, -0.12973922, -0.15691067, 0.14705413, -0.26730233, -0.18121638, 0.02924318),
        (-0.35738257, -0.09039879, 0.07591641, 0.18445086, -0.23000361, 0.34854069, -0.22466033, 0.17399943, 0.21638430, 0.30333756, -0.10469257, -0.17409897, -0.11779989, -0.26722629, -0.10575876, -0.10243715, -0.14537210),
    ),
)
