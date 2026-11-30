"""Replay the retargeted GA cycle against the supplied physics-enabled robot."""
import argparse
import csv
import json
import math
from pathlib import Path

from controller import Supervisor

HERE = Path(__file__).resolve().parent
LEGS = ("L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1")
MOTORS = [f"{leg}_{joint}" for leg in LEGS
          for joint in ("hip_joint", "thigh_joint", "knee_joint")]


def read_cycle():
    with (HERE/"gait_webots_rad.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["Phase", *MOTORS]:
            raise ValueError("Incorrect columns in gait_webots_rad.csv.")
        frames = [tuple(float(row[name]) for name in MOTORS) for row in reader]
    if len(frames) != 300 or any(not all(map(math.isfinite, row)) for row in frames):
        raise ValueError("Expected 300 frames with finite motor positions.")
    metadata = json.loads((HERE/"retarget_metrics.json").read_text(encoding="utf-8"))
    return frames, metadata


def command(motors, q):
    for motor, angle in zip(motors, q):
        motor.setPosition(angle)


def run(robot, args):
    frames, metadata = read_cycle()
    tick = int(robot.getBasicTimeStep())
    ticks_per_frame = round(1000*metadata["sample_seconds"]/tick)
    if ticks_per_frame < 1 or abs(ticks_per_frame*tick - 1000*metadata["sample_seconds"]) > 1e-8:
        raise ValueError("The world time step must divide the gait frame period exactly.")
    motors = [robot.getDevice(name) for name in MOTORS]
    sensors = [robot.getDevice(name+"_sensor") for name in MOTORS]
    if any(device is None for device in motors+sensors):
        raise RuntimeError("The robot does not expose all 24 motors and position sensors.")
    for i, (motor, sensor) in enumerate(zip(motors, sensors)):
        if any(not motor.getMinPosition() <= q[i] <= motor.getMaxPosition() for q in frames):
            raise ValueError(f"Gait commands exceed the modeled travel of {MOTORS[i]}.")
        motor.setVelocity(min(1.9, motor.getMaxVelocity()))
        sensor.enable(tick)

    # Initialise the pose once. Subsequent motion is exclusively motor
    # control under physics. The controller never moves the body directly
    # during playback.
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
    for _ in range(round(800/tick)):
        if robot.step(tick) == -1:
            return None
    origin = body.getPosition()
    print("GA playback ready: 300 frames, 24 motors, physics enabled.", flush=True)

    counts = 0
    observations = []
    while not args.cycles or counts < args.cycles:
        min_z = math.inf
        max_tilt = 0.0
        squared_error = 0.0
        for q in frames:
            command(motors, q)
            for _ in range(ticks_per_frame):
                if robot.step(tick) == -1:
                    return None
            p = body.getPosition()
            min_z = min(min_z, p[2])
            max_tilt = max(max_tilt, math.degrees(math.acos(
                max(-1.0, min(1.0, body.getOrientation()[8])))))
            squared_error += sum((sensor.getValue()-target)**2
                                 for sensor, target in zip(sensors, q))
        counts += 1
        p = body.getPosition()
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=0, help="run indefinitely when zero")
    args = parser.parse_args()
    robot = Supervisor()
    try:
        report = run(robot, args)
        if args.cycles and report is not None:
            robot.simulationQuit(0)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"GA playback failed: {error}", flush=True)
        if isinstance(error, FileNotFoundError):
            print("Generate the gait first: python run_part1.py", flush=True)
        if args.cycles:
            robot.simulationQuit(1)


if __name__ == "__main__":
    main()