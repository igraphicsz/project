"""Move the real Panda back to its home pose.

Uses csc376_franky's move_home: the miniPC moves the robot itself, from wherever
it is, to libfranka's home pose (protocol.HOME_JOINT_POSITIONS). Nothing is
planned on this PC and no path is checked for collisions: look at the robot and
clear the way first. Ctrl+C stops the robot.

Run:  python gohome.py                 move home at the default speed
      python gohome.py --speed 0.1     slower (0 < speed <= 1, capped by the server)
      python gohome.py --open          also open the gripper once home
"""

import argparse

import numpy as np

from csc376_franky import FrankaJointTrajectoryController
from csc376_franky.protocol import HOME_JOINT_POSITIONS


def main():
    parser = argparse.ArgumentParser(description="Move the real Panda to its home pose.")
    parser.add_argument("--speed", type=float, default=0.2,
                        help="speed factor for move_home (default 0.2)")
    parser.add_argument("--open", action="store_true",
                        help="open the gripper once the robot is home (drops anything it holds)")
    args = parser.parse_args()
    if not 0 < args.speed <= 1:
        parser.error("--speed must be in (0, 1]")

    np.set_printoptions(precision=3, suppress=True)
    home = np.array(HOME_JOINT_POSITIONS)
    with FrankaJointTrajectoryController() as robot:
        q = np.array(robot.get_current_joint_positions())
        print(f"current joints: {q}")
        print(f"home joints:    {home}")
        print(f"largest joint change: {np.abs(home - q).max():.3f} rad, speed factor {args.speed}")
        if robot.gripper is not None and robot.gripper.is_grasped:
            print("[warning] the gripper is holding something")

        if input("Clear the way, then type yes to move home: ").strip().lower() != "yes":
            print("You did not type yes; the robot will not move.")
            return

        robot.move_home(speed_factor=args.speed)
        print("Home.")

        if args.open:
            if robot.gripper is None:
                print("No gripper on the server; not opening.")
            else:
                robot.gripper.open(0.05)
                print("Gripper open.")


if __name__ == "__main__":
    main()
