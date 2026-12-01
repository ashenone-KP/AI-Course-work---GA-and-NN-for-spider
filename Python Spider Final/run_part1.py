"""Generate the M33174 reference gait, its evaluation plots and Webots playback files."""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ga import FIRST_SETTINGS, FOLLOW_SETTINGS, LEG_ORDER, SEED, evolve_cycle, search_pose
from webots_mapping import export_webots_gait


# Generate the results next to the script, regardless of the terminal's current folder.
RESULTS = Path(__file__).resolve().parent / "results"
# Use 300 equally spaced samples from phase 0 up to, but excluding, phase 1.
# Phase 1 would repeat the starting point of the same walking cycle.
PHASE = np.arange(300) / 300

# The lecturer's model places the eight leg bases around an ellipse. BASE_YAW is
# the outward direction of each leg at zero coxa angle, in the order in ga.LEG_ORDER.
# Joint angles and trigonometry use radians, while XYZ distances use model units.
BASE_YAW = np.deg2rad([45, 75, 105, 135, -135, -105, -75, -45])
COXA_PITCH = math.radians(30)
LENGTHS = (1.2, 0.7, 1.0)
ANCHORS = np.column_stack((1.5 * np.cos(BASE_YAW), np.sin(BASE_YAW), np.zeros(8)))
# Repeat the starting angles and search limits for one leg across all eight legs.
# These are working limits for the simplified model. See webots_mapping.py for
# the physical robot's distinct motor angles and travel limits.
NEUTRAL = np.tile(np.deg2rad([0, -45, -55]), 8)
LOWER = np.tile(np.deg2rad([-32, -74, -89]), 8)
UPPER = np.tile(np.deg2rad([32, -12, -22]), 8)


def foot_positions(poses):
    """Return the eight foot positions for each pose using the supplied leg geometry."""
    # Unpack each 24-angle candidate into eight triples of coxa, femur and tibia
    # angles. The femur and tibia pitches build on the preceding segment's pitch.
    legs = poses.reshape(-1, 8, 3)
    yaw = BASE_YAW + legs[:, :, 0]
    femur = COXA_PITCH + legs[:, :, 1]
    tibia = femur + legs[:, :, 2]
    coxa_length, femur_length, tibia_length = LENGTHS
    # The cosine of each pitch gives its horizontal reach. The sine gives its
    # height. Add the three segment contributions, then turn the horizontal
    # reach into X and Y using the leg's yaw and add its attachment point.
    reach = coxa_length * math.cos(COXA_PITCH) + femur_length * np.cos(femur) + tibia_length * np.cos(tibia)
    height = coxa_length * math.sin(COXA_PITCH) + femur_length * np.sin(femur) + tibia_length * np.sin(tibia)
    return ANCHORS + np.stack((reach * np.cos(yaw), reach * np.sin(yaw), height), axis=2)


def leg_joints(leg, angles):
    """Return the base and the three segment endpoints for the static pose preview."""
    yaw = BASE_YAW[leg] + angles[0]
    femur = COXA_PITCH + angles[1]
    pitches = (COXA_PITCH, femur, femur + angles[2])
    points = [ANCHORS[leg]]
    # Start at the body. Walking along the three segment vectors in order gives
    # the four points we draw. The last point should match the fitness model's foot.
    for length, pitch in zip(LENGTHS, pitches):
        reach = length * math.cos(pitch)
        direction = [reach * math.cos(yaw), reach * math.sin(yaw), length * math.sin(pitch)]
        points.append(points[-1] + direction)
    return np.asarray(points)


def walking_targets(neutral_feet):
    # Stride and lift are in model units. A duty fraction of 0.60 keeps a leg in
    # stance for 60% of the cycle. The two groups briefly overlap on the floor
    # because each group is in stance for more than half a cycle.
    stride, height, duty = 0.44, 0.20, 0.60
    # Store the desired XYZ for each foot and mark whether it is supporting the body.
    targets = np.zeros((len(PHASE), 8, 3))
    stance = np.zeros((len(PHASE), 8), dtype=bool)
    for frame, phase in enumerate(PHASE):
        for leg, neutral_foot in enumerate(neutral_feet):
            # Alternate two groups of four legs, with a half-cycle phase offset.
            leg_phase = (phase + 0.5 * (leg % 2)) % 1
            if leg_phase < duty:
                # A foot planted on the ground moves backwards relative to a
                # body moving forward. Keep the foot at its neutral height.
                x = stride * (0.5 - leg_phase / duty)
                z = 0
                stance[frame, leg] = True
            else:
                # Scale the swing portion to 0 through 1. The cosine moves the
                # foot from the back of the step to the front. The squared sine
                # lifts it to a peak midway through and brings it back to floor height.
                swing = (leg_phase - duty) / (1 - duty)
                x = -0.5 * stride * math.cos(math.pi * swing)
                z = height * math.sin(math.pi * swing) ** 2
            # Each foot moves along X and Z. The neutral Y keeps its lateral position.
            targets[frame, leg] = neutral_foot + [x, 0, z]
    return targets, stance


def compare_operators(targets, floor):
    # Run the workshop comparison for the full GA, with mutation disabled, and
    # with crossover disabled. Match the seed, starting pose and evaluation budget
    # within each group. Only the operator setting changes in the comparison.
    variants = (FIRST_SETTINGS, dict(FIRST_SETTINGS, mutation_rate=0),
                dict(FIRST_SETTINGS, crossover_rate=0))
    # The initial population is evaluated as well as each subsequent generation.
    budget = FIRST_SETTINGS["population"] * (FIRST_SETTINGS["generations"] + 1)
    rows = []
    # Three poses and five seeds give 15 matched comparisons. Each comparison
    # runs all three configurations and records the final best fitness for each.
    for frame in (0, 75, 150):
        for seed in range(SEED + 501, SEED + 506):
            initial_scores = []
            final_scores = []
            for settings in variants:
                _, history = search_pose(
                    targets[frame], NEUTRAL, foot_positions, (LOWER, UPPER), floor,
                    settings, seed,
                )
                initial_scores.append(history[0, 0])
                final_scores.append(history[-1, 0])
            # Check that every run in the group starts with the same best fitness.
            if initial_scores.count(initial_scores[0]) != len(variants):
                raise ValueError("The operator comparisons must start with the same fitness.")
            rows.append([PHASE[frame], seed, budget, initial_scores[0]] + final_scores)
    return rows


def write_csv(filename, columns, rows):
    # One header row names the quantities, followed by the rows of results.
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def check_gait(angles, feet, targets, stance, floor, history, seam_before):
    # Tracking error is the straight-line distance between each foot and its target.
    # Measure the jump at the loop boundary separately because np.diff only compares
    # adjacent rows inside the table. Reporting degrees makes these jumps easy to read.
    foot_error = np.linalg.norm(feet - targets, axis=2)
    seam = np.degrees(np.abs(angles[-1] - angles[0])).max()
    step = np.degrees(np.abs(np.diff(angles, axis=0))).max()
    floor_depth = max(0.0, floor - feet[:, :, 2].min())
    plotted_feet = [leg_joints(leg, angles[75, 3 * leg:3 * leg + 3])[-1] for leg in range(8)]
    # These project thresholds check the generated poses before exporting them.
    # Stance counts check the planned gait. The Webots run measures actual motion.
    checks = {
        "300 finite 24-angle poses": angles.shape == (300, 24) and np.isfinite(angles).all(),
        "Joint limits": np.all(angles >= LOWER) and np.all(angles <= UPPER),
        "Plotted legs match the fitness model": np.allclose(plotted_feet, feet[75], atol=1e-10),
        "Foot tracking": foot_error.mean() < 0.008 and foot_error.max() < 0.04,
        "Floor clearance": floor_depth < 0.005,
        "At least four planned stance feet": np.all(stance.sum(axis=1) >= 4),
        "Cycle continuity": seam < 2 and step < 3.5 and seam <= seam_before + 1e-12,
        "Best fitness rises and elitism preserves it":
            history[-1, 0] > history[0, 0] and np.all(np.diff(history[:, 0]) >= -1e-12),
    }
    # A failed check stops the run and names the problem before the results are saved.
    for name, passed in checks.items():
        if not passed:
            raise ValueError(f"Gait check failed: {name}")
    metrics = {
        "mean_foot_error": float(foot_error.mean()),
        "max_foot_error": float(foot_error.max()),
        "max_floor_depth": float(floor_depth),
        "min_planned_stance_legs": int(stance.sum(axis=1).min()),
        "max_step_degrees": float(max(step, seam)),
        "seam_step_degrees_before_refinement": seam_before,
        "seam_step_degrees": float(seam),
    }
    return metrics, list(checks)


def save_plots(history, comparison, angles, stance):
    # The line chart shows convergence during the initial pose search.
    # The best trace shows the best candidate. The average shows the whole population.
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(history[:, 0], label="Best")
    ax.plot(history[:, 1], label="Average")
    ax.set(xlabel="Generation", ylabel="Fitness (higher is better)",
           title="GA fitness during the initial pose search")
    ax.legend()
    fig.savefig(RESULTS / "ga_evaluation.png", dpi=150)
    plt.close(fig)

    # The last three columns hold the final scores for the three configurations.
    # A perfect score is 1, so a shorter bar means a smaller remaining error in fitness.
    final_fitness = np.asarray(comparison)[:, -3:]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.bar(["Full GA", "No mutation", "No crossover"], (1 - final_fitness).mean(axis=0))
    ax.set(ylabel="Mean gap to ideal fitness (lower is better)",
           title="GA operator comparison across 15 matched trials")
    fig.savefig(RESULTS / "operator_comparison.png", dpi=150)
    plt.close(fig)

    # Draw the same pose used in the numerical geometry check. Use the foot
    # phase to colour each leg so the static picture shows the two groups.
    fig = plt.figure(figsize=(8, 5), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    frame = 75
    outline = np.linspace(0, 2 * np.pi, 100)
    ax.plot(1.5 * np.cos(outline), np.sin(outline), np.zeros(100), color="black")
    for leg, pose in enumerate(angles[frame].reshape(8, 3)):
        points = leg_joints(leg, pose)
        color = "tab:blue" if stance[frame, leg] else "tab:orange"
        ax.plot(points[:, 0], points[:, 1], points[:, 2], color=color, marker="o")
    ax.set(xlabel="X (forward)", ylabel="Y", zlabel="Z (height)", zlim=(-1, 1),
           title="Pose at frame 76 (blue standing, orange swinging)")
    ax.set_box_aspect((7.7, 7, 3.2))
    fig.savefig(RESULTS / "gait_pose.png", dpi=150)
    plt.close(fig)


def main():
    # Pipeline: plan foot targets, evolve the joint angles, check the gait,
    # compare GA operators, convert the gait for Webots, then save the evidence.
    RESULTS.mkdir(exist_ok=True)
    neutral_feet = foot_positions(np.array([NEUTRAL]))[0]
    targets, stance = walking_targets(neutral_feet)
    print("Evolving 300 poses for the coursework model...", flush=True)
    angles, history, seam_before = evolve_cycle(
        targets, NEUTRAL, foot_positions, (LOWER, UPPER), FOLLOW_SETTINGS, FIRST_SETTINGS, SEED
    )
    feet = foot_positions(angles)
    floor = neutral_feet[0, 2]
    metrics, checks = check_gait(angles, feet, targets, stance, floor, history, seam_before)
    comparison = compare_operators(targets, floor)
    print("Mapping the gait to the Webots robot...", flush=True)
    # Send the foot motion relative to the standing position. The Webots mapper
    # scales those offsets and adds them to its robot's own standing position.
    metrics.update(export_webots_gait(PHASE, feet - neutral_feet))

    # Label the coursework table by phase, leg, and joint. Webots receives the
    # separate motor table produced by export_webots_gait().
    joints = [f"{leg}_{joint}" for leg in LEG_ORDER for joint in ("coxa", "femur", "tibia")]
    write_csv("gait_angles_rad.csv", ["Phase"] + joints, np.column_stack((PHASE, angles)))
    write_csv("gait_metrics.csv", metrics.keys(), [metrics.values()])
    write_csv("operator_comparison.csv",
              ["Phase", "Seed", "EvaluationsPerMethod", "InitialFitness",
               "FullGA", "NoMutation", "NoCrossover"], comparison)
    checks += ["Matched operator trials", "Webots motor limits, command speed and tracking"]
    write_csv("test_report.csv", ["Check", "Status"], [(name, "PASS") for name in checks])
    save_plots(history, comparison, angles, stance)
    print(f"{len(checks)} checks passed. Results saved in {RESULTS}.")


# Run the pipeline when this file is launched as a script.
if __name__ == "__main__":
    main()
