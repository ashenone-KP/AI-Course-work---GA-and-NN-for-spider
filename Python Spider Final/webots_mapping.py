"""Convert the coursework model's foot motion to the supplied Webots robot."""

import json
from pathlib import Path

import numpy as np

from ga import FIRST_SETTINGS, FOLLOW_SETTINGS, LEG_ORDER, SEED, evolve_cycle


# Webots starts the playback script from its controller folder. Write the motor
# table and the timing metadata there so the script can load both by filename.
CONTROLLER = Path(__file__).resolve().parent / "Webots GA" / "controllers" / "ga_playback"
# The left and right sides are mirror images. HIP_X lists the forward offsets
# of the eight hip anchors in the same order as the chromosome.
SIDE = np.array([1, 1, 1, 1, -1, -1, -1, -1])
HIP_X = np.array([0.4875, 0.1625, -0.1625, -0.4875, -0.4875, -0.1625, 0.1625, 0.4875])
# Use 0.42 metres of Webots displacement for each unit of coursework-model
# displacement. One gait frame lasts two 8 ms physics steps, or 16 ms.
METRES_PER_MODEL_UNIT = 0.42
FRAME_SECONDS = 0.016
MOTOR_SPEED_LIMIT = 1.9


def foot_positions(poses):
    """Calculate foot positions using the anchor points and axes in SpiderOctopod.proto."""
    # Split each pose into eight motor triples, then collect the angles into
    # three arrays of shape (poses, legs) so we can score a batch of candidates.
    hip, thigh, knee = poses.reshape(-1, 8, 3).transpose(2, 0, 1)
    # Compute lateral reach and height in the leg's local YZ plane using its
    # segment lengths. The knee angle adds to the thigh angle. Then apply the
    # fixed roll of the leg mount, with a different sign on either side.
    roll = SIDE * 0.785400
    y0 = SIDE * (0.5 + 0.6 * np.cos(thigh)) + 0.7 * np.sin(thigh + knee)
    z0 = SIDE * 0.6 * np.sin(thigh) - 0.7 * np.cos(thigh + knee)
    y = y0 * np.cos(roll) - z0 * np.sin(roll)
    z = y0 * np.sin(roll) + z0 * np.cos(roll)

    # The Webots hip rotates around a tilted axis from the supplied robot model.
    # Normalise its Y and Z components before applying the rotation. The
    # projection term preserves the component lying along the axis.
    axis_length = np.hypot(0.707108, 0.707105)
    axis_y = -SIDE * 0.707108 / axis_length
    axis_z = 0.707105 / axis_length
    sine = np.sin(hip)
    cosine = np.cos(hip)
    projection = (y * axis_y + z * axis_z) * (1 - cosine)
    # Rotate the foot around its hip, then add the hip's fixed X and Y anchor
    # offsets. The result is eight XYZ foot points per candidate.
    return np.stack((
        HIP_X + sine * (axis_y * z - axis_z * y),
        0.20 * SIDE + y * cosine + projection * axis_y,
        z * cosine + projection * axis_z,
    ), axis=2)


def export_webots_gait(phase, foot_displacements):
    # Start with the supplied robot's standing angles, mirrored left and right.
    # Repeat the three motor position limits for each leg.
    neutral = np.column_stack((np.zeros(8), -1.07 * SIDE, 0.58 * SIDE)).ravel()
    lower = np.tile([-1.5708, -1.5708, -2.0], 8)
    upper = np.tile([1.5708, 1.5708, 1.0], 8)
    neutral_feet = foot_positions(np.array([neutral]))[0]
    # The coursework model and Webots robot have different standing foot
    # positions and joint axes. Transfer the motion of each foot around its
    # standing position, then solve for the angles on the Webots robot.
    targets = neutral_feet + METRES_PER_MODEL_UNIT * foot_displacements

    # Use the same GA operators. Smaller angle changes support the motor targets
    # for the closely spaced frames. These settings apply to the Webots search.
    follow = dict(FOLLOW_SETTINGS, generations=110, mutation_size=0.0035, start_spread=0.006)
    first = dict(FIRST_SETTINGS, mutation_size=0.012)
    angles, _, _ = evolve_cycle(
        targets, neutral, foot_positions, (lower, upper), follow, first, SEED + 1000
    )

    # Check the tracking error in metres and peak requested speed in radians
    # per second. Include the last-to-first jump because the controller loops.
    feet = foot_positions(angles)
    tracking_error = np.linalg.norm(feet - targets, axis=2)
    max_step = max(np.abs(np.diff(angles, axis=0)).max(), np.abs(angles[-1] - angles[0]).max())
    max_speed = max_step / FRAME_SECONDS
    if not np.isfinite(angles).all() or np.any(angles < lower) or np.any(angles > upper):
        raise ValueError("Webots motor angles must be finite and within the robot's limits.")
    if tracking_error.max() >= 0.025 or max_speed >= MOTOR_SPEED_LIMIT:
        raise ValueError("The Webots gait exceeds the tracking or motor speed limit.")

    # Match the header to the exact motor names in the supplied Webots model.
    # Each row contains the phase followed by all 24 motor targets in radians.
    motors = [f"{leg}_{joint}_joint" for leg in LEG_ORDER for joint in ("hip", "thigh", "knee")]
    np.savetxt(CONTROLLER / "gait_webots_rad.csv", np.column_stack((phase, angles)),
               fmt="%.17g", delimiter=",", header=",".join(["Phase"] + motors), comments="")
    # Set the initial body height from the lowest foot in frame 0, with 14 mm
    # of clearance so the feet settle onto the floor when physics starts.
    metadata = {
        "sample_seconds": FRAME_SECONDS,
        "initial_body_height_m": float(-feet[0, :, 2].min() + 0.014),
    }
    (CONTROLLER / "retarget_metrics.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    # Pass these checks back to the main script for its gait metrics CSV.
    return {
        "webots_max_foot_error_m": float(tracking_error.max()),
        "max_motor_speed_rad_s": float(max_speed),
    }
