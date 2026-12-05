"""Replay saved actions using the native Mountain Car and Reacher renderers."""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.gymnasium_study import episode_path, fit_folder, read_json, save_json
from src.gym_systems import TASKS

COLORS = {"tracking": "#007c99", "action": "#b96022", "grid": "#dbe5eb", "text": "#192b3a"}


def select_cases(rows, methods):
    cases = []
    for method in methods:
        group = [row for row in rows if row["method"] == method]
        for result, key in (("success", "confirmation_step"), ("failure", "closest_tracking")):
            options = [row for row in group
                       if row.get("elapsed_steps", 1) and bool(row["success"]) == (result == "success")]
            if options:
                case = min(options, key=lambda row: (row[key], row["fit"], row["seed"]))
                cases.append((method, result, case))
    return cases


def decorate(frame, design, episode, step):
    view = Image.fromarray(frame)
    width = view.width + view.width % 2
    height = view.height + view.height % 2
    panel = Image.new("RGB", (width, height + 180), "#f5f8fa")
    panel.paste(view, (0, 0))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=13)
    heading = ImageFont.load_default(size=17)
    label = design["methods"][episode["method"]]
    header = f"{design['environment']}  |  {label}  |  seed {episode['seed']}"
    draw.text((12, height + 7), header, font=heading, fill=COLORS["text"])
    hit = episode["success_step"]
    if hit is not None and step >= hit:
        status = f"Success confirmed at step {hit}"
    elif step == len(episode["actions"]):
        status = "Episode ended without confirmed success"
    else:
        status = "Running"
    draw.text((12, height + 31), f"Step {step}/{len(episode['actions'])}  ·  {status}",
              font=font, fill=COLORS["text"])
    tracking = np.array(episode["tracking"])
    actions = np.asarray(episode["actions"])
    effort = np.r_[0., np.linalg.norm(actions, axis=1)] if len(actions) else np.array([0.])
    for side, (values, color, name) in enumerate((
            (tracking, COLORS["tracking"], design["task"]["tracking_label"]),
            (effort, COLORS["action"], "Action norm (native units)"))):
        left = 12 + side * width // 2
        right = left + width // 2 - 24
        top, bottom = height + 80, height + 161
        threshold = design["task"]["threshold"] if side == 0 else 0.
        lo, hi = min(float(values.min()), threshold), max(float(values.max()), threshold)
        span = max(hi - lo, 1e-10)
        coords = [(left + k * (right - left) / max(1, len(values) - 1),
                   bottom - (v - lo) / span * (bottom - top)) for k, v in enumerate(values[:step+1])]
        axis_y = bottom - (threshold - lo) / span * (bottom - top)
        draw.rectangle((left, top, right, bottom), fill="white", outline=COLORS["grid"])
        draw.line((left, axis_y, right, axis_y), fill=COLORS["grid"], width=1)
        if len(coords) > 1:
            draw.line(coords, fill=color, width=2)
        x, y = coords[-1]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        draw.text((left, height + 55), f"{name}  {values[step]:.2f}", font=font, fill=color)
    return panel


def render_episode(design, episode, output):
    import imageio.v2 as imageio

    system = design["system"]
    task = TASKS[system]
    with task.make(render_mode="rgb_array") as env:
        if episode.get("case") is None:
            observation, _ = env.reset(seed=episode["seed"])
        else:
            observation = task.control.reset(env, episode["seed"], episode["case"]["coordinates"])
        expected = np.asarray(episode["states"])
        np.testing.assert_allclose(task.encode(observation), expected[0], rtol=1e-7, atol=1e-8)
        total = len(episode["actions"])
        stride = max(1, (total + 99) // 100)
        hit = episode["success_step"]
        frames = [decorate(env.render(), design, episode, 0)]
        for step, action in enumerate(episode["actions"], start=1):
            native = np.asarray(action, dtype=env.action_space.dtype).reshape(env.action_space.shape)
            obs, reward, terminated, truncated, _ = env.step(native)
            np.testing.assert_allclose(task.encode(obs), expected[step], rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(reward, episode["rewards"][step - 1], rtol=1e-8, atol=1e-8)
            if step % stride == 0 or step in (total, hit):
                frames.append(decorate(env.render(), design, episode, step))
        if total and (bool(terminated), bool(truncated)) != (episode["terminated"], episode["truncated"]):
            raise ValueError("Replay ending flags differ from the saved trajectory")

    frames[0].save(output.with_suffix(".gif"), save_all=True, append_images=frames[1:], duration=80, loop=0)
    with imageio.get_writer(output.with_suffix(".mp4"), fps=12.5, codec="libx264", macro_block_size=None) as video:
        for frame in frames:
            video.append_data(np.asarray(frame))


def render_cases(path, design, rows):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    media = Path(path) / "media"
    media.mkdir(exist_ok=True)
    selection = []
    for method, result, row in select_cases(rows, design["methods"]):
        source = episode_path(fit_folder(path, row["fit"]), method, row["seed"])
        output = media / f"{method}-{result}"
        episode = read_json(source)
        render_episode(design, episode, output)
        save_json(output.with_suffix(".json"), episode)
        selection.append({"method": method, "result": result, "fit": row["fit"], "seed": row["seed"],
                          "trajectory": output.with_suffix(".json").name, "source": str(source.relative_to(path)),
                          "gif": output.with_suffix(".gif").name, "mp4": output.with_suffix(".mp4").name})
    save_json(media / "cases.json", selection)
    return selection
