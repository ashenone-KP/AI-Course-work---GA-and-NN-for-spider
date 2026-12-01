"""Replay the retargeted GA cycle against the supplied physics-enabled robot."""
import argparse
import csv
import json
import math
from pathlib import Path

# Webots provides this module to controllers launched by the simulator.
from controller import Supervisor

# Load the generated gait and timing data from the controller's own folder.
HERE = Path(__file__).resolve().parent
LEGS = ("L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1")
MOTORS = [f"{leg}_{joint}" for leg in LEGS
          for joint in ("hip_joint", "thigh_joint", "knee_joint")]


def read_cycle():
    # Check the headers before converting each row into a tuple of motor angles.
    # Phase is a label. The motor targets are the 24 values sent to the robot.
    with (HERE/"gait_webots_rad.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["Phase", *MOTORS]:
            raise ValueError("Incorrect columns in gait_webots_rad.csv.")
        frames = [tuple(float(row[name]) for name in MOTORS) for row in reader]
    if len(frames) != 300 or any(not all(map(math.isfinite, row)) for row in frames):
        raise ValueError("Expected 300 frames with finite motor positions.")
    # The companion JSON gives the frame duration and the starting body height.
    metadata = json.loads((HERE/"retarget_metrics.json").read_text(encoding="utf-8"))
    return frames, metadata


def command(motors, q):
    # Send each joint its target angle in radians, using the same order as the CSV.
    for motor, angle in zip(motors, q):
        motor.setPosition(angle)


def run(robot, args):
    frames, metadata = read_cycle()
    # Webots steps in milliseconds. At 8 ms per simulation step and 16 ms per
    # gait frame, hold each motor target for exactly two simulation steps.
    tick = int(robot.getBasicTimeStep())
    ticks_per_frame = round(1000*metadata["sample_seconds"]/tick)
    if ticks_per_frame < 1 or abs(ticks_per_frame*tick - 1000*metadata["sample_seconds"]) > 1e-8:
        raise ValueError("The world time step must divide the gait frame period exactly.")
    # Motors accept angle requests. Position sensors report the angles that
    # the joints actually reach under physics.
    motors = [robot.getDevice(name) for name in MOTORS]
    sensors = [robot.getDevice(name+"_sensor") for name in MOTORS]
    if any(device is None for device in motors+sensors):
        raise RuntimeError("The robot does not expose all 24 motors and position sensors.")
    # Check the whole cycle against the limits from the running robot before play.
    for i, (motor, sensor) in enumerate(zip(motors, sensors)):
        if any(not motor.getMinPosition() <= q[i] <= motor.getMaxPosition() for q in frames):
            raise ValueError(f"Gait commands exceed the modeled travel of {MOTORS[i]}.")
        motor.setVelocity(min(1.9, motor.getMaxVelocity()))
        sensor.enable(tick)

    # Set the first joint positions and body height once, using the labels
    # added to the robot model. After that, the motors and simulated ground
    # contact drive the motion.
    body = robot.getSelf()
    xyz = body.getField("translation")
    start = xyz.getSFVec3f()
    xyz.setSFVec3f([start[0], start[1], metadata["initial_body_height_m"]])
    for name, angle in zip(MOTORS, frames[0]):
        joint = body.getFromProtoDef("GA_"+name)
        if joint is None:
            raise RuntimeError(f"Missing initialisation joint DEF for {name}.")
        joint.setJointPosition(angle)
    command(motors, frames[0])
    body.resetPhysics()
    # Give the spider 0.8 seconds to settle before measuring forward travel.
    for _ in range(round(800/tick)):
        if robot.step(tick) == -1:
            return None
    origin = body.getPosition()
    print("GA playback ready: 300 frames, 24 motors, physics enabled.", flush=True)

    counts = 0
    observations = []
    # Normal playback repeats indefinitely. A finite cycle count is used when
    # running a physics test and saving a report.
    while not args.cycles or counts < args.cycles:
        min_z = math.inf
        max_tilt = 0.0
        squared_error = 0.0
        for q in frames:
            # Advance physics while holding this frame, then sample the robot.
            command(motors, q)
            for _ in range(ticks_per_frame):
                if robot.step(tick) == -1:
                    return None
            p = body.getPosition()
            min_z = min(min_z, p[2])
            # The bottom-right rotation matrix entry is the alignment of the
            # robot's up axis with world up. Convert that alignment to degrees.
            max_tilt = max(max_tilt, math.degrees(math.acos(
                max(-1.0, min(1.0, body.getOrientation()[8])))))
            # Add the squared gap between measured and commanded motor angles.
            squared_error += sum((sensor.getValue()-target)**2
                                 for sensor, target in zip(sensors, q))
        counts += 1
        p = body.getPosition()
        # Travel is measured from the settled start position. Height, tilt and
        # root-mean-square joint tracking error describe the most recent cycle.
        report = {"cycles": counts, "frames_per_cycle": len(frames), "motors": len(motors),
                  "forward_m": p[0]-origin[0], "lateral_m": p[1]-origin[1],
                  "min_body_z_m_last_cycle": min_z, "max_tilt_deg_last_cycle": max_tilt,
                  "rms_motor_error_rad_last_cycle": math.sqrt(squared_error/(len(frames)*len(motors)))}
        print("GA_CYCLE "+json.dumps(report), flush=True)
        if args.cycles:
            observations.append(report)
            (HERE/"physics_test.json").write_text(
                json.dumps(observations, indent=2)+"\n", encoding="utf-8")
    return report


def main():
    # Webots can pass --cycles as a controller argument for a bounded test run.
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=0, help="run indefinitely when zero")
    args = parser.parse_args()
    robot = Supervisor()
    try:
        report = run(robot, args)
        if args.cycles and report is not None:
            robot.simulationQuit(0)
    except (OSError, ValueError, RuntimeError) as error:
        # Name the startup problem in the Webots console. A finite test exits
        # with an error code so a failed run is visible to the test command.
        print(f"GA playback failed: {error}", flush=True)
        if isinstance(error, FileNotFoundError):
            print("Generate the gait first: python run_part1.py", flush=True)
        if args.cycles:
            robot.simulationQuit(1)


if __name__ == "__main__":
    main()
