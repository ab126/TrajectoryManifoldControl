"""Record effective native simulator parameters without relying on defaults."""

import hashlib
import inspect
from functools import partial
from pathlib import Path

import numpy as np


def serial(value):
    if isinstance(value, (str, bool, int, float, np.number)):
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return str(value)
        return value.item() if isinstance(value, np.generic) else value
    if isinstance(value, dict):
        return {str(key): serial(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [serial(item) for item in value]
    return None


def callable_spec(function):
    if function is None:
        return {"callable": "native observation"}
    callable_ = function.func if isinstance(function, partial) else function
    parameters = function.keywords if isinstance(function, partial) else {}
    return dict(callable=callable_.__name__, module=callable_.__module__,
                parameters={key: callable_spec(value) if callable(value) else serial(value)
                            for key, value in parameters.items()},
                source=inspect.getsource(callable_))


def plant_specification(env, task):
    plant = env.unwrapped
    source = Path(inspect.getfile(type(plant)))
    wrappers = []
    wrapper = env
    while wrapper is not plant:
        wrappers.append(type(wrapper).__name__)
        wrapper = wrapper.env
    plant.reset(seed=0)
    specification = dict(
        id=env.spec.id, kwargs=serial(env.spec.kwargs), wrappers=wrappers,
        entry_point=env.spec.entry_point, source_file=source.name,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        model_observation_size=len(task.weights), native_observation=dict(
            low=serial(plant.observation_space.low), high=serial(plant.observation_space.high),
            dtype=str(plant.observation_space.dtype)),
        native_action_space=repr(env.action_space), reset_labels=task.control.labels,
        reset_bounds=task.control.bounds, chart="identity in recorded state coordinates",
        comparator=task.comparator_label, reward="native step reward",
        termination="native termination or truncation, or manifest study cap",
        control_reference=callable_spec(task.control.reference),
        reset=callable_spec(task.control.set_coordinates),
        observation_encoding=callable_spec(task.plant_state),
        comparator_definition=callable_spec(task.comparator or task.control.lqr),
        chart_scales=task.control.chart_scale, angular_chart_dimensions=task.control.angular_dims,
    )
    if task.env_id == "Pusher-v5":
        from src.gym_contact_comparators import PUSHER_WAYPOINTS

        specification["comparator_parameters"] = dict(
            candidates=PUSHER_WAYPOINTS, joint_damping_gain=2.8, ik_max_evaluations=24,
            approach_steps=30, lower_steps=15, push_stride=4, score_dwell=5,
            privileged_model=True)
    elif task.env_id == "HumanoidStandup-v5":
        from src.gym_contact_comparators import STANDUP_KNOTS

        specification["comparator_parameters"] = dict(
            action_knots=STANDUP_KNOTS, steps_per_knot=15, development_seeds=[915000, 915001],
            minimum_height_m=1.05, minimum_upright_cosine=.88, dwell=10, privileged_model=True)
    if hasattr(plant, "model"):
        model = plant.model
        names = ("qpos0", "body_mass", "body_inertia", "body_pos", "body_quat", "geom_size",
                 "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
                 "jnt_type", "jnt_axis", "jnt_range", "jnt_qposadr", "jnt_dofadr",
                 "dof_damping", "dof_armature", "actuator_gear", "actuator_ctrlrange",
                 "actuator_trnid", "actuator_gainprm", "actuator_biasprm")
        specification.update(
            timestep=plant.dt, frame_skip=plant.frame_skip, joints=[model.joint(i).name for i in range(model.njnt)],
            model_arrays={name: serial(getattr(model, name)) for name in names},
            solver={name: serial(getattr(model.opt, name)) for name in
                    ("gravity", "timestep", "integrator", "iterations", "solver", "tolerance", "density", "viscosity")},
            assets={asset.name: hashlib.sha256(asset.read_bytes()).hexdigest()
                    for asset in sorted((source.parent / "assets").glob("*.xml"))},
        )
    elif task.env_id.startswith("LunarLander"):
        module = inspect.getmodule(type(plant))
        specification.update(timestep=1 / module.FPS,
                             constants={key: serial(val) for key, val in vars(module).items()
                                        if key.isupper() and isinstance(val, (float, int, list, tuple))},
                             world_gravity=list(plant.world.gravity),
                             bodies=[dict(mass=body.mass, inertia=body.inertia,
                                          fixtures=[dict(density=f.density, friction=f.friction,
                                                         restitution=f.restitution,
                                                         vertices=serial(f.shape.vertices))
                                                    for f in body.fixtures])
                                     for body in (plant.lander, *plant.legs)])
    else:
        specification["constants"] = {key: serial(value) for key in dir(plant)
                                       if (key.isupper() or key in ("g", "m", "l", "dt", "max_speed", "max_torque"))
                                       and isinstance((value := getattr(plant, key)), (float, int, list, tuple, np.ndarray))}
    return serial(specification)
