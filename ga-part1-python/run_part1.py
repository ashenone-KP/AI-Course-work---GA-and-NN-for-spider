"""Generate, test and preview the M33174 Part 1 gait in Python."""
import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np


# Week 2 selection, crossover and mutation
@dataclass(frozen=True)
class Settings:
    population: int = 89
    generations: int = 95
    crossover_rate: float = 0.65
    mutation_rate: float = 0.08
    mutation_size: float = 0.006
    start_spread: float = 0.008


def evolve(score, lower, upper, anchor, settings, seed, existing_pose=None):
    """Return the winning pose and a best/average fitness trace."""
    rng = np.random.default_rng(seed)
    count = settings.population
    width = upper - lower
    population = rng.uniform(lower, upper, size=(count, lower.size))

    # Start some random poses near the last successful pose when possible.
    nearby = int(0.8 * count)
    population[:nearby] = anchor + rng.uniform(
        -1, 1, size=(nearby, lower.size)
    ) * settings.start_spread * width
    population[0] = anchor
    if existing_pose is not None:
        population[1] = existing_pose
    np.clip(population, lower, upper, out=population)

    history = np.empty((settings.generations + 1, 2))
    paired_count = 2 * (count // 2)
    for generation in range(settings.generations + 1):
        fitness = score(population)
        best = int(np.argmax(fitness))
        history[generation] = fitness[best], fitness.mean()
        if generation == settings.generations:
            return population[best].copy(), history

        # Two distinct candidates compete for each parent slot.
        first = rng.integers(count, size=paired_count)
        second = rng.integers(count - 1, size=paired_count)
        second += second >= first
        winners = np.where(fitness[first] >= fitness[second], first, second)
        children = population[winners].copy()

        # One cut per pair, at a boundary between three-angle leg blocks.
        cuts = 3 * rng.integers(1, 8, size=paired_count // 2)
        crossing = rng.random(paired_count // 2) < settings.crossover_rate
        tail = crossing[:, None] & (np.arange(lower.size) >= cuts[:, None])
        first_child = children[::2]
        second_child = children[1::2]
        original_tail = first_child[tail].copy()
        first_child[tail] = second_child[tail]
        second_child[tail] = original_tail

        children = children[:count - 1]
        mutate = rng.random(children.shape) < settings.mutation_rate
        change = rng.uniform(-1, 1, children.shape) * settings.mutation_size * width
        np.clip(children + mutate * change, lower, upper, out=children)
        # One elite survives unchanged.
        population = np.vstack((population[best], children))

    raise RuntimeError("The GA did not reach its configured stopping point.")


# Supplied spider geometry and walking targets
LEGS = ("L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1")
PHASE = np.arange(300) / 300
STANDING_YAW = np.deg2rad([45, 75, 105, 135, -135, -105, -75, -45])
COXA_PITCH = np.deg2rad(30)
MAT_ANCHORS = np.column_stack((
    1.5 * np.cos(STANDING_YAW), np.sin(STANDING_YAW), np.zeros(8)
))
SIDE = np.array([1, 1, 1, 1, -1, -1, -1, -1])
WEBOTS_X = np.array([.4875, .1625, -.1625, -.4875, -.4875, -.1625, .1625, .4875])
PERIOD = 0.016
WEBOTS_SCALE = 0.42


@dataclass(frozen=True)
class Model:
    feet: Callable
    neutral: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def neutral_feet(self):
        return self.feet(self.neutral[None, :])[0]


def simplified_feet(poses):
    """Endpoint calculation from the lecturer's forward_leg_kinematics2.m."""
    yaw = STANDING_YAW + poses[:, ::3]
    femur = COXA_PITCH + poses[:, 1::3]
    tibia = femur + poses[:, 2::3]
    reach = 1.2 * np.cos(COXA_PITCH) + 0.7 * np.cos(femur) + np.cos(tibia)
    height = 1.2 * np.sin(COXA_PITCH) + 0.7 * np.sin(femur) + np.sin(tibia)
    return MAT_ANCHORS + np.stack((reach * np.cos(yaw), reach * np.sin(yaw), height), axis=2)


def simplified_joints(pose):
    """Return the four points per leg for one pose drawing."""
    yaw = STANDING_YAW + pose[::3]
    femur = COXA_PITCH + pose[1::3]
    tibia = femur + pose[2::3]
    pitch = np.column_stack((np.full(8, COXA_PITCH), femur, tibia))
    horizontal = np.cos(pitch)
    direction = np.stack((horizontal * np.cos(yaw[:, None]),
                          horizontal * np.sin(yaw[:, None]), np.sin(pitch)), axis=2)
    segments = direction * np.array([1.2, 0.7, 1.0])[None, :, None]
    return np.concatenate((MAT_ANCHORS[:, None, :],
                           MAT_ANCHORS[:, None, :] + np.cumsum(segments, axis=1)), axis=1)


def webots_feet(poses):
    """Foot geometry of SpiderOctopod.proto, using its tilted hip axes."""
    hip, thigh, knee = poses[:, ::3], poses[:, 1::3], poses[:, 2::3]
    roll = SIDE * 0.785400
    y0 = SIDE * (0.5 + 0.6 * np.cos(thigh)) + 0.7 * np.sin(thigh + knee)
    z0 = SIDE * 0.6 * np.sin(thigh) - 0.7 * np.cos(thigh + knee)
    y = y0 * np.cos(roll) - z0 * np.sin(roll)
    z = y0 * np.sin(roll) + z0 * np.cos(roll)
    axis_length = np.hypot(0.707108, 0.707105)
    axis_y = -SIDE * 0.707108 / axis_length
    axis_z = 0.707105 / axis_length
    along_axis = (y * axis_y + z * axis_z) * (1 - np.cos(hip))
    return np.stack((
        WEBOTS_X + np.sin(hip) * (axis_y * z - axis_z * y),
        0.20 * SIDE + y * np.cos(hip) + along_axis * axis_y,
        z * np.cos(hip) + along_axis * axis_z,
    ), axis=2)


def walking_targets(neutral_feet):
    """Choose body-relative targets for two alternating groups of four legs."""
    stride, height, duty = 0.44, 0.20, 0.60
    leg_phase = (PHASE[:, None] + np.tile([0, .5], 4)) % 1
    stance = leg_phase < duty
    offset = stride * (0.5 - leg_phase / duty)
    lift = np.zeros_like(offset)
    swing = (leg_phase[~stance] - duty) / (1 - duty)
    # At lift-off and touchdown the swing target matches the stance speed.
    # This removes the abrupt velocity change of the old half-cosine.
    offset[~stance] = stride * (swing - 0.5) - (
        stride * np.sin(2 * np.pi * swing) / (2 * np.pi * duty)
    )
    lift[~stance] = height * np.sin(np.pi * swing) ** 2
    targets = neutral_feet + np.stack((offset, np.zeros_like(offset), lift), axis=2)
    return targets, stance, PHASE * stride / duty


SIMPLIFIED = Model(simplified_feet,
                   np.tile(np.deg2rad([0, -45, -55]), 8),
                   np.tile(np.deg2rad([-32, -74, -89]), 8),
                   np.tile(np.deg2rad([32, -12, -22]), 8))
WEBOTS = Model(webots_feet,
               np.column_stack((np.zeros(8), -1.07 * SIDE, 0.58 * SIDE)).reshape(24),
               np.tile([-1.5708, -1.5708, -2.0], 8),
               np.tile([1.5708, 1.5708, 1.0], 8))


# Gait search, export and tests
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONTROLLER = ROOT / "Webots GA" / "controllers" / "ga_playback"
SEED = 33174
WARM = Settings()
COLD = replace(WARM, population=121, generations=260, mutation_size=.024, start_spread=.075)
WEBOTS_WARM = replace(WARM, generations=110, mutation_size=.0035, start_spread=.006)
WEBOTS_COLD = replace(COLD, mutation_size=.012)
SIM_COLUMNS = [f"{leg}_{joint}" for leg in LEGS for joint in ("coxa", "femur", "tibia")]
MOTOR_COLUMNS = [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "knee")]
COMPARISON_COLUMNS = (
    "Phase", "Seed", "EvaluationsPerMethod", "InitialFitness", "FullGA", "NoMutation", "NoCrossover"
)


def pose_score(poses, model, target, anchor, floor, continuity_weight=0.003):
    """Higher fitness means more accurate feet and smaller jumps."""
    feet = model.feet(poses)
    distance = np.mean(np.sum((feet - target) ** 2, axis=2), axis=1)
    penetration = np.mean(np.maximum(0, floor - feet[:, :, 2]) ** 2, axis=1)
    change = np.mean((poses - anchor) ** 2, axis=1)
    return 1 / (1 + distance + 5 * penetration + continuity_weight * change)


def search_pose(model, target, anchor, floor, settings, seed, *,
                existing_pose=None, continuity_weight=0.003):
    def fitness(poses):
        return pose_score(poses, model, target, anchor, floor, continuity_weight)

    return evolve(fitness, model.lower, model.upper, anchor, settings, seed, existing_pose)


def evolve_cycle(model, targets, warm, cold, seed):
    floor = model.neutral_feet()[0, 2]
    prior, cold_history = search_pose(model, targets[-1], model.neutral, floor, cold, seed)
    angles = np.empty((len(targets), 24))
    history = np.empty((len(targets), warm.generations + 1, 2))
    for frame, target in enumerate(targets):
        angles[frame], history[frame] = search_pose(
            model, target, prior, floor, warm, seed + frame + 1
        )
        prior = angles[frame]
    seam_before = np.max(np.abs(angles[-1] - angles[0]))
    refine_cycle_join(angles, model, targets, floor, warm, seed)
    return angles, history, cold_history, float(np.degrees(seam_before))


def refine_cycle_join(angles, model, targets, floor, settings, seed):
    """Evolve the two seam poses using their neighbours on both sides."""
    local = replace(settings, generations=110, start_spread=.005,
                    mutation_size=settings.mutation_size * .65)
    length = len(angles)
    # Since the first and last frame are neighbours, handle them as such.
    # Keep the original pose as a candidate. Replace it only when it
    # improves the continuity-aware fitness and reduces the local jump.
    for index, frame in enumerate((length - 1, 0, length - 1, 0)):
        neighbours = angles[[(frame - 1) % length, (frame + 1) % length]]
        anchor = neighbours.mean(axis=0)
        earlier = angles[frame]
        candidate, _ = search_pose(
            model, targets[frame], anchor, floor, local, seed + 2001 + index,
            existing_pose=earlier, continuity_weight=.06,
        )
        scores = pose_score(np.stack((earlier, candidate)),
                            model, targets[frame], anchor, floor, .06)
        old_jump = np.abs(earlier - neighbours).max()
        new_jump = np.abs(candidate - neighbours).max()
        other_endpoint = angles[0 if frame == length - 1 else -1]
        old_seam = np.abs(earlier - other_endpoint).max()
        new_seam = np.abs(candidate - other_endpoint).max()
        if scores[1] >= scores[0] and new_jump < old_jump and new_seam <= old_seam:
            angles[frame] = candidate


def compare_operators(targets):
    """Repeat the workshop experiment with common starting populations."""
    settings = (COLD, replace(COLD, mutation_rate=0), replace(COLD, crossover_rate=0))
    trials = []
    floor = SIMPLIFIED.neutral_feet()[0, 2]
    budget = COLD.population * (COLD.generations + 1)
    for frame in (0, 75, 150):
        for seed in range(SEED + 501, SEED + 506):
            traces = [search_pose(SIMPLIFIED, targets[frame], SIMPLIFIED.neutral,
                                  floor, options, seed)[1] for options in settings]
            initial = traces[0][0, 0]
            if any(trace[0, 0] != initial for trace in traces):
                raise RuntimeError("Workshop variants must start with the same fitness.")
            trials.append([PHASE[frame], seed, budget, initial, *(trace[-1, 0] for trace in traces)])
    return np.asarray(trials)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def read_csv(path, columns):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != list(columns):
            raise ValueError(f"The headers in {path.name} are incorrect.")
        return np.array([list(map(float, row)) for row in reader])


def write_gait(data):
    phase = data["phase"]
    foot_error = np.linalg.norm(data["feet"] - data["targets"], axis=2)
    step_angles = np.degrees(np.abs(np.roll(data["angles"], -1, axis=0) - data["angles"]))
    floor = SIMPLIFIED.neutral_feet()[0, 2]
    metrics = {
        "mean_foot_error": float(foot_error.mean()),
        "max_foot_error": float(foot_error.max()),
        "max_floor_depth": float(max(0, floor - data["feet"][:, :, 2].min())),
        "min_planned_stance_legs": int(data["stance"].sum(axis=1).min()),
        "max_step_degrees": float(step_angles.max()),
        "seam_step_degrees_before_refinement": float(data["seam_before"]),
        "seam_step_degrees": float(step_angles[-1].max()),
    }
    mapped = data["webots_angles"]
    webots_feet = WEBOTS.feet(mapped)
    webots_error = np.linalg.norm(webots_feet - data["webots_targets"], axis=2)
    max_speed = np.abs(np.roll(mapped, -1, axis=0) - mapped).max() / PERIOD
    if not np.isfinite(max_speed) or max_speed >= 1.9:
        raise ValueError("Computed Webots pace exceeds the 1.9 rad/s controller limit.")
    metadata = {
        "frames": len(phase), "motors": 24, "metres_per_model_unit": WEBOTS_SCALE,
        "sample_seconds": PERIOD, "mean_GA_foot_error_m": float(webots_error.mean()),
        "max_GA_foot_error_m": float(webots_error.max()),
        "max_command_speed_rad_s": float(max_speed),
        "initial_body_height_m": float(-webots_feet[0, :, 2].min() + 0.014),
    }
    write_csv(RESULTS / "gait_angles_rad.csv", ["Phase", *SIM_COLUMNS],
              np.column_stack((phase, data["angles"])))
    write_csv(CONTROLLER / "gait_webots_rad.csv", ["Phase", *MOTOR_COLUMNS],
              np.column_stack((phase, data["webots_angles"])))
    write_csv(RESULTS / "operator_comparison.csv", COMPARISON_COLUMNS, data["comparison"])

    write_csv(RESULTS / "gait_metrics.csv", metrics.keys(), [metrics.values()])
    (CONTROLLER / "retarget_metrics.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(RESULTS / "course_gait.npz", **data)
    print(f"Mean foot error {metrics['mean_foot_error']:.5f} model units. "
          f"Loop join {metrics['seam_step_degrees']:.2f} degrees.")


def run_tests(data):
    """Check the saved files and the default gait, including Webots inputs."""
    angles = data["angles"]
    feet = data["feet"]
    targets = data["targets"]
    row = data["comparison"]
    checks = []

    def check(label, condition):
        if not condition:
            raise RuntimeError(f"Check failed: {label}")
        checks.append((label, "PASS"))

    check("300 finite 24-angle poses", angles.shape == (300, 24) and np.isfinite(angles).all())
    check("MATLAB-model bounds", np.all((angles >= SIMPLIFIED.lower) & (angles <= SIMPLIFIED.upper)))
    check("Foot positions match the displayed segment tips", np.allclose(
        np.stack([simplified_joints(pose)[:, -1, :] for pose in angles]), feet, atol=1e-12, rtol=0
    ))
    error = np.linalg.norm(feet - targets, axis=2)
    check("Gait tracking", error.mean() < .008 and error.max() < .04)
    floor = SIMPLIFIED.neutral_feet()[0, 2]
    check("Floor penetration under 0.005 model units", floor - feet[:, :, 2].min() < .005)
    check("At least four planned stance feet per frame", np.all(data["stance"].sum(axis=1) >= 4))
    step = np.degrees(np.abs(np.roll(angles, -1, axis=0) - angles))
    check("Cycle continuity", step[-1].max() < 2 and step.max() < 3.5)
    check("Loop refinement preserves or reduces the seam jump",
          step[-1].max() <= float(data["seam_before"]) + 1e-12)
    stance = data["stance"]
    target_x = targets[:, :, 0] + data["body_x"][:, None]
    during_stance = stance[1:] & stance[:-1]
    check("Stance targets are stationary in world coordinates",
          np.max(np.abs(np.diff(target_x, axis=0)[during_stance])) < 1e-12)
    histories = data["history"][:, :, 0]
    # The recorded trace describes the forward GA run before the seam pass.
    check("Elitism and fitness gains", np.all(np.diff(histories, axis=1) >= -1e-12)
          and np.all(histories[:, -1] > histories[:, 0]))
    check("Fifteen matched workshop trials", row.shape == (15, 7)
          and np.all(row[:, 2] == COLD.population * (COLD.generations + 1))
          and np.all(row[:, 4:] >= row[:, 3, None]))
    settings = replace(WARM, population=100, generations=8)
    args = (SIMPLIFIED, targets[0], SIMPLIFIED.neutral, floor, settings, SEED)
    first, a = search_pose(*args)
    second, b = search_pose(*args)
    check("Repeatability with an even population", np.array_equal(first, second) and np.array_equal(a, b))
    data_csv = read_csv(RESULTS / "gait_angles_rad.csv", ["Phase", *SIM_COLUMNS])
    check("Angle CSV and joint order", np.array_equal(data_csv, np.column_stack((PHASE, angles))))

    webots_csv = read_csv(CONTROLLER / "gait_webots_rad.csv", ["Phase", *MOTOR_COLUMNS])
    mapped = data["webots_angles"]
    check("Webots CSV and motor order", np.array_equal(webots_csv, np.column_stack((PHASE, mapped))))
    meta = json.loads((CONTROLLER / "retarget_metrics.json").read_text(encoding="utf-8"))
    check("Webots motor limits and tracking", np.all((mapped >= WEBOTS.lower) & (mapped <= WEBOTS.upper))
          and meta["max_GA_foot_error_m"] < .025 and meta["max_command_speed_rad_s"] < 1.9)
    write_csv(RESULTS / "test_report.csv", ["Check", "Status"], checks)
    for label, status in checks:
        print(f"{status}  {label}")


def generate():
    started = perf_counter()
    RESULTS.mkdir(exist_ok=True)
    neutral = SIMPLIFIED.neutral_feet()
    targets, stance, body_x = walking_targets(neutral)
    print("Evolving 300 spider poses...", flush=True)
    angles, history, cold_history, seam_before = evolve_cycle(SIMPLIFIED, targets, WARM, COLD, SEED)
    feet = SIMPLIFIED.feet(angles)
    webots_targets = WEBOTS.neutral_feet() + WEBOTS_SCALE * (feet - neutral)
    print("Evolving the corresponding Webots motor poses...", flush=True)
    mapped, _, _, _ = evolve_cycle(WEBOTS, webots_targets, WEBOTS_WARM, WEBOTS_COLD, SEED + 1000)
    comparison = compare_operators(targets)
    data = dict(angles=angles, phase=PHASE, targets=targets, stance=stance, body_x=body_x,
                feet=feet, history=history, cold_history=cold_history, comparison=comparison,
                webots_angles=mapped, webots_targets=webots_targets, seam_before=seam_before)
    write_gait(data)
    print(f"Saved 300 poses and 15 GA comparisons in {perf_counter() - started:.1f} seconds.")
    return data


def load():
    path = RESULTS / "course_gait.npz"
    if not path.exists():
        raise FileNotFoundError("No saved gait yet. Run python run_part1.py first.")
    with np.load(path) as saved:
        return dict(saved)


# Optional Matplotlib graphs and gait preview
BLUE = "#165d88"
ORANGE = "#c65b16"
GRAY = "#a5b2bc"


def gait_view(data):
    """Build a diagram and return its frame update function."""
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(9.5, 6.4), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.set(xlim=(-3.5, 4.2), ylim=(-3.5, 3.5), zlim=(-.8, 1.2),
           xlabel="Forward (X)", ylabel="Y", zlabel="Height (Z)")
    ax.set_box_aspect((7.7, 7, 3.2))
    ax.view_init(elev=29, azim=-47)
    ax.plot_wireframe(*ground_grid(), color="#93aab9", alpha=.29, linewidth=.6)
    ellipse = np.linspace(0, 2 * np.pi, 100)
    body, = ax.plot([], [], [], color="#172634", linewidth=2.2)
    nose, = ax.plot([], [], [], "^", color="#172634", markersize=5)
    legs = [ax.plot([], [], [], color="#263a4b", linewidth=1.8)[0] for _ in range(8)]
    feet = [ax.plot([], [], [], "o", markersize=5)[0] for _ in range(8)]
    joints = np.stack([simplified_joints(angle) for angle in data["angles"]])

    def update(index):
        x = data["body_x"][index]
        body.set_data_3d(1.5 * np.cos(ellipse) + x, np.sin(ellipse), np.zeros(100))
        nose.set_data_3d([1.63 + x], [0], [0])
        for i, points in enumerate(joints[index] + [x, 0, 0]):
            legs[i].set_data_3d(*points.T)
            feet[i].set_data_3d(*points[-1:, :].T)
            feet[i].set_color(BLUE if data["stance"][index, i] else ORANGE)
        ax.set_title(f"Spider walking cycle · Frame {index + 1} of 300\n"
                     "Blue, stance    Orange, swing", loc="left", fontsize=12)
        return [body, nose, *legs, *feet]

    return fig, update


def ground_grid():
    x, y = np.meshgrid(np.linspace(-3.5, 4.2, 13), np.linspace(-3.5, 3.5, 11))
    return x, y, np.full_like(x, SIMPLIFIED.neutral_feet()[0, 2])


def animate(data):
    from matplotlib import pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, update = gait_view(data)
    animation = FuncAnimation(fig, update, frames=len(data["phase"]), interval=24,
                              cache_frame_data=False)
    plt.show()
    return animation


def save_plots(data, folder):
    from matplotlib import pyplot as plt

    phase = data["phase"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    fig.suptitle("Spider gait and genetic algorithm", fontsize=19, fontweight="bold")
    for ax in axes.flat:
        ax.grid(color="#e0e6eb", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 0]
    gap = np.maximum(1 - data["cold_history"], np.finfo(float).eps)
    ax.semilogy(gap[:, 0], color=BLUE, label="Best", linewidth=1.9)
    ax.semilogy(gap[:, 1], color=ORANGE, label="Average", linewidth=1.4)
    ax.set(title="Fitness during the first search", xlabel="Generation",
           ylabel="Gap to ideal fitness of 1")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    errors = np.linalg.norm(data["feet"] - data["targets"], axis=2)
    ax.plot(phase, errors.mean(axis=1), label="Mean across feet", color=BLUE)
    ax.plot(phase, errors.max(axis=1), label="Largest", color=ORANGE)
    ax.set(title="Foot tracking through the cycle", xlabel="Phase", ylabel="Error (model units)")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    for leg, color, leg_name in ((0, BLUE, "L1"), (1, ORANGE, "L2")):
        ax.plot(phase, data["feet"][:, leg, 2], color=color, label=f"{leg_name} actual")
        ax.plot(phase, data["targets"][:, leg, 2], "--", color=color, label=f"{leg_name} target")
    ax.set(title="Adjacent feet alternate stance and swing", xlabel="Phase", ylabel="Height (model units)")
    ax.legend(frameon=False, ncol=2)

    ax = axes[1, 1]
    trials = np.maximum(1 - data["comparison"][:, 4:], np.finfo(float).eps)
    ax.semilogy(range(3), trials.T, "-o", color=GRAY, markersize=2, linewidth=.8)
    ax.semilogy(range(3), np.median(trials, axis=0), "-o", color=BLUE, linewidth=2.1)
    ax.set(xticks=range(3), xticklabels=["Full GA", "No mutation", "No crossover"],
           title="Workshop experiment with 15 matched runs", ylabel="Final gap to ideal fitness of 1")
    fig.savefig(folder / "ga_evaluation.png", dpi=150)
    plt.close(fig)

    pose, update = gait_view(data)
    update(75)
    pose.savefig(folder / "gait_pose.png", dpi=150)
    plt.close(pose)
    print("Saved ga_evaluation.png and gait_pose.png.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="test the saved gait and motor tables")
    mode.add_argument("--view", action="store_true", help="open the saved gait animation")
    mode.add_argument("--no-plots", action="store_true", help="generate the gait and CSVs without Matplotlib")
    args = parser.parse_args()

    if args.test:
        run_tests(load())
    elif args.view:
        animate(load())
    else:
        data = generate()
        run_tests(data)
        if not args.no_plots:
            try:
                save_plots(data, RESULTS)
            except ModuleNotFoundError as error:
                if error.name != "matplotlib":
                    raise
                print("Gait and tests saved. Install matplotlib to generate charts.")


if __name__ == "__main__":
    main()
