"""Lay a cardboard deck on the finished piers.

The cardboard stands upright on its long edge at a fixed spot on the table.
The Panda
1. comes down from above and grips the top edge across the board's thickness
   (the length and width are far wider than the hand opens);
2. lifts it and carries it upright over the bridge, hand pointing down as for
   a block;
3. turns the hand 90° about the gripped edge, so the board swings from upright
   to flat (the hand then points sideways, fingers one above the other);
4. lowers it flat onto the pier tops, lets go and slides the fingers out sideways.

The piers come from proj.py (same end points, block size and layout) and are
drawn already built: this script only moves the cardboard.

With the hand pointing sideways its housing reaches about 10.4 cm below the
fingertip centre, so the deck must be high enough for the hand to clear the
table; the plan prints how low the hand and wrist go.

Switches (same meaning as in proj.py)
- DRY_RUN = True: only plan and print.
- DRY_RUN = False, RUN_ON_REAL = False: preview in Swift.
- DRY_RUN = False, RUN_ON_REAL = True: preview, type yes once, then the real
  robot runs the same steps.
"""

from dataclasses import dataclass
import math

import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3

import proj
from proj import (
    BLOCK_H,
    BLOCK_L,
    BLOCK_W,
    CART_ACC,
    CART_JERK,
    CART_VEL,
    PLACE_DROP,
    TABLE_Z,
    TRANSFER_MARGIN,
    Step,
    check_steps,
    joint_trajectory,
    run_steps,
    solve_ik,
    tcp_pose,
    vertical_trajectory,
)
from csc376_franky.motion_generator import RuckigMotionGenerator


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

# Cardboard size [length along the bridge, width across it, thickness] in metres. MEASURE.
CARD_L, CARD_W, CARD_T = 0.53, 0.09, 0.004

# Where the cardboard stands upright, on its long edge: (x, y) of the middle of
# its bottom edge and the direction (yaw) of its long edge. Parallel to the
# bridge (yaw 90° for a bridge along y) turns the board flat with a plain 90°
# turn of the hand. MEASURE / TO DECIDE: reachable, clear of the bridge and the
# supply stacks.
CARD_STAND = (0.45, 0.22, math.pi / 2)
CARD_STAND_Z = TABLE_Z  # height of the board's bottom edge (the stand's slot)

# How far in from the edge the fingers grip the board (fingertip centre to edge).
CARD_GRASP_DEPTH = 0.015
CARD_OPEN_WIDTH = CARD_T + 0.02     # opening before gripping
CARD_RELEASE_WIDTH = CARD_T + 0.01  # opening to let go on the bridge
CARD_GRASP_FORCE = 10.0             # lower than for blocks, not to crush the board
APPROACH_HEIGHT = 0.05              # how far above the top edge the fingers start their descent
RETREAT_DISTANCE = CARD_GRASP_DEPTH + 0.03  # sideways slide out after letting go

# Bridge end points: the same as proj.py, so the piers match.
END_A = proj.DEFAULT_END_A
END_B = proj.DEFAULT_END_B

# Width of a Franka finger along the board edge, and the clearance wanted on
# each side of it, for checking where the lower finger can go.
FINGER_WIDTH = 0.022
FINGER_SIDE_CLEARANCE = 0.005

DRY_RUN = False
RUN_ON_REAL = False

# Boxes around the links that can come low when the hand points sideways, in
# each link's own frame (from the Panda meshes): (link, min corner, max corner).
LOW_PARTS = [
    ("panda_hand", (-0.032, -0.104, -0.026), (0.032, 0.101, 0.066)),
    ("panda_link7", (-0.044, -0.044, 0.052), (0.081, 0.081, 0.107)),
    ("panda_link6", (-0.048, -0.051, -0.044), (0.132, 0.082, 0.056)),
]


# ---------------------------------------------------------------------------
# Bridge geometry (from proj.py's layout)
# ---------------------------------------------------------------------------

@dataclass
class Bridge:
    placements: list          # pier blocks, already built
    pier_centers: list        # xy of each pier, from end A to end B
    pier_half: float          # half the pier footprint
    top: float                # height of the pier tops
    u: np.ndarray             # unit vector along the bridge (A -> B), horizontal
    middle: np.ndarray        # xy of the bridge middle


def bridge_geometry() -> Bridge:
    placements, _report, _warnings, top = proj.plan_layout(END_A, END_B)
    piers: dict[str, list] = {}
    for p in placements:
        if p.name.startswith("pier"):
            piers.setdefault(p.name.split("-")[0], []).append(p.center[:2])
    names = sorted(piers, key=lambda k: int(k[4:]))
    centers = [np.mean(piers[k], axis=0) for k in names]
    axis = END_B[:2] - END_A[:2]
    u = np.append(axis / np.linalg.norm(axis), 0.0)
    # Half the pier length along the bridge: the cross blocks' outer faces, or
    # half a block length for the blocks lying along it.
    pier_half = max(
        BLOCK_L / 2,
        max(float(np.max(np.abs((np.array(piers[k]) - c) @ u[:2]))) for k, c in zip(names, centers)) + BLOCK_W / 2,
    )
    return Bridge(
        [p for p in placements if p.name.startswith("pier")],
        centers,
        pier_half,
        top,
        u,
        (END_A[:2] + END_B[:2]) / 2,
    )


def grip_offset(bridge: Bridge, warnings: list) -> float:
    """Where along the bridge (from its middle, along u) the fingers grip the board.

    The lower finger is under the board while it is lowered, so it must not
    land on a pier top: either the board overhangs the piers enough on the
    gripped side, or the finger goes into the gap between two piers. Pick the
    gap nearest the middle.
    """

    overhang = CARD_W / 2 - bridge.pier_half
    if overhang >= CARD_GRASP_DEPTH + FINGER_SIDE_CLEARANCE:
        return 0.0
    needed = FINGER_WIDTH + 2 * FINGER_SIDE_CLEARANCE
    best = None
    for a, b in zip(bridge.pier_centers, bridge.pier_centers[1:]):
        gap = float(np.linalg.norm(b - a)) - 2 * bridge.pier_half
        offset = float(np.dot((a + b) / 2 - bridge.middle, bridge.u[:2]))
        if best is None or abs(offset) < abs(best[0]):
            best = (offset, gap)
    if best is None:
        warnings.append("Only one pier: the lower finger would land on it; widen the board")
        return 0.0
    if best[1] < needed:
        warnings.append(
            f"The gap between the middle piers is {best[1] * 100:.1f} cm; the lower finger "
            f"needs {needed * 100:.1f} cm"
        )
    return best[0]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def linear_trajectory(panda, gen, q0, target_xyz):
    """Straight Cartesian line to target_xyz, keeping the current orientation."""

    start = panda.fkine(q0)
    target = SE3.Rt(start.R, np.asarray(target_xyz, dtype=float))
    cart, dt = gen.calculate_cartesian_pose_trajectory(start, target, CART_VEL, CART_ACC, CART_JERK)
    return gen.cartesian_pose_to_joint_trajectory(panda, q0, cart), dt


def flat_rotation(approach: np.ndarray, fingers_up: bool) -> np.ndarray:
    """Hand orientation with the board flat: the hand points along `approach`
    (horizontal) and the fingers close vertically."""

    z = approach / np.linalg.norm(approach)
    y = np.array([0.0, 0.0, 1.0 if fingers_up else -1.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def lowest_point(panda, q) -> float:
    """Lowest height reached by the hand, link 7 and link 6 boxes at q."""

    low = math.inf
    for link, lo, hi in LOW_PARTS:
        T = panda.fkine(q, end=link)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        low = min(low, float(np.min((T.R @ corners.T)[2] + T.t[2])))
    return low


def solve_ik_flat(panda, pose: SE3, q_prev: np.ndarray) -> np.ndarray:
    """IK for any hand orientation. proj.solve_ik is tuned for a hand pointing
    down; with the hand pointing sideways its seeds can miss or land in an odd
    configuration. Try many seeds and keep the solution nearest a standard
    elbow-up posture turned towards the target (as proj.solve_ik does), well
    inside the joint limits, so the straight-line moves that follow have room."""

    lo, hi = panda.qlim
    nominal = np.array(panda.qr, dtype=float)
    nominal[0] = math.atan2(pose.t[1], pose.t[0])
    rng = np.random.default_rng(0)
    seeds = [np.asarray(q_prev, dtype=float), nominal] + [rng.uniform(lo, hi) for _ in range(150)]
    margin = 0.15  # rad kept from every joint limit
    best = None
    for seed in seeds:
        sol = panda.ikine_LM(pose, q0=seed, tol=1e-12, method="sugihara", k=1e-4, slimit=1)
        if not sol.success or np.any(sol.q < lo + margin) or np.any(sol.q > hi - margin):
            continue
        cost = np.linalg.norm(sol.q[:6] - nominal[:6]) + 0.3 * np.linalg.norm(sol.q - q_prev)
        if best is None or cost < best[0]:
            best = (cost, np.asarray(sol.q))
    if best is None:
        raise RuntimeError(f"No IK solution for {np.round(pose.t, 3)}: the target may be out of reach")
    return best[1]


def ik_follow(panda, q_prev: np.ndarray, target: SE3, n: int = 30) -> np.ndarray:
    """Joint positions for `target`, reached by following the hand from its
    current pose to `target` in n small steps, each IK seeded from the one
    before. The arm keeps the configuration it is in, so turning the board or
    carrying it does not swing the arm round into another one. Falls back to
    solve_ik_flat if a step fails."""

    lo, hi = panda.qlim
    start = panda.fkine(q_prev)
    q = np.asarray(q_prev, dtype=float)
    for i in range(1, n + 1):
        sol = panda.ikine_LM(start.interp(target, i / n), q0=q, tol=1e-12, method="sugihara", k=1e-4, slimit=1)
        if not sol.success or np.any(sol.q < lo) or np.any(sol.q > hi) or np.abs(sol.q - q).max() > 0.5:
            return solve_ik_flat(panda, target, q_prev)
        q = np.asarray(sol.q)
    return q


def plan_cardboard(panda, q_start):
    """Steps to pick the upright board, turn it flat and lay it on the piers.

    Returns (steps, report, warnings, board pose on the stand, board pose in
    the hand frame).
    """

    report, warnings = [], []
    bridge = bridge_geometry()
    gen = RuckigMotionGenerator()

    sx, sy, syaw = CARD_STAND
    e = np.array([math.cos(syaw), math.sin(syaw), 0.0])   # long edge on the stand
    stand_mid = np.array([sx, sy, CARD_STAND_Z])

    # Deck target: centred on the bridge, lying on the pier tops.
    deck_center = np.array([*bridge.middle, bridge.top + CARD_T / 2])
    span_out = float(np.dot(bridge.pier_centers[-1] - bridge.pier_centers[0], bridge.u[:2])) + 2 * bridge.pier_half
    report.append(
        f"Board {CARD_L * 100:.1f} x {CARD_W * 100:.1f} x {CARD_T * 100:.2f} cm; "
        f"piers {len(bridge.pier_centers)}, tops at {bridge.top * 100:.1f} cm, "
        f"{span_out * 100:.1f} cm from outer face to outer face"
    )
    if CARD_L < span_out - 2 * bridge.pier_half + 0.02:
        warnings.append("The board is too short to rest on both end piers")
    if CARD_W < 2 * bridge.pier_half - 0.01:
        report.append("The board is narrower than the piers")

    # The hand approaches the gripped long edge from the robot's side.
    v = np.array([-bridge.u[1], bridge.u[0], 0.0])
    n = v if np.dot(v[:2], bridge.middle) > 0 else -v    # from the gripped edge into the board
    g = grip_offset(bridge, warnings)                     # along u, from the middle
    report.append(f"Gripping the edge nearest the robot, {g * 100:+.1f} cm along the bridge from its middle")

    # In the hand (TCP) frame the board is fixed while held: the gripped point
    # is the TCP, the board runs along the hand x axis, its thickness along y
    # and its width along z (the approach direction), the far edge
    # CARD_W - CARD_GRASP_DEPTH beyond the TCP.
    # Height to carry and turn at: the hanging board, and the hand once it
    # points sideways, both clear the piers and the supply stacks.
    hand_below = 0.105
    clear = max(bridge.top, proj.supply_top(), CARD_STAND_Z)
    carry_z = clear + max(CARD_W - CARD_GRASP_DEPTH, hand_below) + TRANSFER_MARGIN

    def plan_variant(R_pick, R_place):
        """The whole pick-turn-place sequence for one way of holding the board."""

        # Grip offset s along the hand x axis (from the board's middle).
        s = g * float(np.dot(R_place[:, 0], bridge.u))
        board_in_hand = SE3.Trans(-s, 0.0, CARD_W / 2 - CARD_GRASP_DEPTH)
        pick_tcp = stand_mid + R_pick[:, 0] * s + np.array([0, 0, CARD_W - CARD_GRASP_DEPTH])
        place_tcp = deck_center - R_place @ board_in_hand.t

        steps = [Step("open gripper for the board", "open", width=CARD_OPEN_WIDTH)]
        q = np.asarray(q_start, dtype=float)

        def joint_move(label, R, xyz, follow=True):
            nonlocal q
            pose = SE3.Rt(R, np.asarray(xyz, dtype=float))
            target = ik_follow(panda, q, pose) if follow else solve_ik(panda, pose, q)
            traj, dt = joint_trajectory(q, target)
            steps.append(Step(label, "move", traj, dt))
            q = traj[-1]

        def line_move(label, xyz):
            nonlocal q
            traj, dt = linear_trajectory(panda, gen, q, xyz)
            steps.append(Step(label, "move", traj, dt))
            q = traj[-1]

        joint_move("board: move above its top edge", R_pick,
                   pick_tcp + [0, 0, CARD_GRASP_DEPTH + APPROACH_HEIGHT], follow=False)
        line_move("board: descend onto the top edge", pick_tcp)
        steps.append(Step("board: grip the edge", "grasp", width=CARD_T, force=CARD_GRASP_FORCE))
        line_move("board: lift it upright", [pick_tcp[0], pick_tcp[1], carry_z])
        # Carry it upright, hand pointing down as for a block, then turn it flat
        # in place over the bridge: the hand turns about the gripped edge, so
        # the board swings up over the bridge.
        joint_move("board: carry it upright over the bridge", R_pick,
                   [place_tcp[0], place_tcp[1], carry_z], follow=False)
        joint_move("board: turn it flat", R_place, [place_tcp[0], place_tcp[1], carry_z])
        line_move("board: lower it onto the piers", place_tcp + [0, 0, PLACE_DROP])
        steps.append(Step("board: let go", "open", width=CARD_RELEASE_WIDTH))
        line_move("board: slide the fingers out", place_tcp + [0, 0, PLACE_DROP] - n * RETREAT_DISTANCE)
        line_move("board: rise clear", [*(place_tcp - n * RETREAT_DISTANCE)[:2], carry_z])
        traj, dt = joint_trajectory(q, np.asarray(q_start, dtype=float))
        steps.append(Step("board: return to the start pose", "move", traj, dt))
        return steps, board_in_hand

    # The board can be held upright from either face and laid flat with the
    # fingers either way up. Plan each way that needs only a 90° turn of the
    # hand and keep the one with the least joint travel: the others push a
    # wrist joint towards its limit and make the arm swing round.
    best = None
    for pick_sign in (1, -1):
        R_pick = tcp_pose(np.zeros(3), syaw if pick_sign > 0 else syaw + math.pi).R
        for fingers_up in (True, False):
            R_place = flat_rotation(n, fingers_up)
            angle = math.acos(np.clip((np.trace(R_place @ R_pick.T) - 1) / 2, -1, 1))
            if angle > math.radians(120):  # 90° up to a slightly skewed stand
                continue
            try:
                variant = plan_variant(R_pick, R_place)
            except RuntimeError:
                continue
            travel = sum(
                np.abs(np.diff(np.asarray(st.q_traj), axis=0)).sum()
                for st in variant[0]
                if st.kind == "move" and "return" not in st.label
            )
            if not check_steps(variant[0]):
                travel -= 1000.0  # prefer a plan the miniPC accepts
            if best is None or travel < best[0]:
                best = (travel, variant)
    if best is None:
        raise RuntimeError("No way of holding the board gives a reachable plan")
    steps, board_in_hand = best[1]
    report.append("The hand turns 90° to lay the board flat")

    # How low the hand and wrist go while the board is lowered and let go.
    low = min(
        lowest_point(panda, qq)
        for st in steps
        if st.kind == "move" and ("lower" in st.label or "slide" in st.label)
        for qq in st.q_traj[::5] + [st.q_traj[-1]]
    )
    report.append(f"While laying the board, the hand/wrist goes down to z = {low * 100:.1f} cm")
    if low < TABLE_Z + 0.005:
        need = bridge.top + (TABLE_Z + 0.01 - low)
        warnings.append(
            f"The hand goes {(TABLE_Z - low) * 100:.1f} cm into the table: the pier tops would have "
            f"to be at least {need * 100:.1f} cm high ({math.ceil((need - TABLE_Z) / BLOCK_H)} layers)"
        )

    board_on_stand = SE3.Trans(stand_mid + [0, 0, CARD_W / 2]) * SE3.Rz(syaw)
    return steps, report, warnings, bridge, board_on_stand, board_in_hand


# ---------------------------------------------------------------------------
# Swift preview
# ---------------------------------------------------------------------------

class CardScene:
    """Draws the built piers and the board, and carries the board with the hand."""

    PIER_COLOR = (0.2, 0.6, 0.9)
    BOARD_COLOR = (0.8, 0.65, 0.4)
    MARKER_COLOR = (0.9, 0.2, 0.2)

    def __init__(self, panda, visualizer, bridge, board_on_stand, board_in_hand):
        self.panda = panda
        self.visualizer = visualizer
        self.board_in_hand = board_in_hand
        self.held = False
        try:
            import spatialgeometry as sg

            for p in bridge.placements:
                pose = SE3.Trans(p.center) * SE3.Rz(p.yaw)
                visualizer.env.add(sg.Cuboid(scale=[BLOCK_L, BLOCK_W, BLOCK_H], pose=pose, color=self.PIER_COLOR))
            # Upright on the stand: long edge along x of board_on_stand, thickness along y.
            self.board = sg.Cuboid(scale=[CARD_L, CARD_T, CARD_W], pose=board_on_stand, color=self.BOARD_COLOR)
            visualizer.env.add(self.board)
            visualizer.set_trajectory_callback(self._follow)
            self.ok = True
        except Exception as error:
            print(f"Could not draw the scene in Swift ({error}); previewing the robot only.")
            self.ok = False

    def _follow(self, _index):
        if self.held:
            # In the hand frame the board's length is along x, thickness along y, width along z.
            self.board.T = (self.panda.fkine(self.visualizer.q) * self.board_in_hand).A

    def after_step(self, st):
        if not self.ok:
            return
        if st.kind == "grasp":
            self.held = True
        elif st.kind == "open" and self.held:
            self.held = False
            self.board.T = (SE3.Trans(0, 0, -PLACE_DROP) * SE3(self.board.T)).A


def preview(steps, visualizer, scene):
    for st in steps:
        print("[preview] " + st.label)
        if st.kind == "move":
            visualizer.run_joint_trajectory(st.q_traj, st.dt)
        else:
            visualizer.move_gripper(st.width, proj.GRIPPER_SPEED)
            scene.after_step(st)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    np.set_printoptions(precision=3, suppress=True)
    panda = rtb.models.Panda()

    real_robot = None
    if RUN_ON_REAL and not DRY_RUN:
        from csc376_franky import FrankaJointTrajectoryController

        real_robot = FrankaJointTrajectoryController()
        q_start = real_robot.get_current_joint_positions()
    else:
        q_start = panda.qr

    steps, report, warnings, bridge, board_on_stand, board_in_hand = plan_cardboard(panda, q_start)
    print("== Cardboard deck ==")
    for line in report:
        print(" ", line)
    for w in warnings:
        print("  [warning]", w)
    total = sum(st.duration for st in steps)
    print(f"  {len(steps)} steps, about {total:.0f} s")
    problems = check_steps(steps)
    for problem in problems:
        print("  [problem]", problem)
    if DRY_RUN:
        return

    from csc376_franky.visualizer import RtbVisualizer

    visualizer = RtbVisualizer(panda, q_start, real_robot=real_robot)
    try:
        scene = CardScene(panda, visualizer, bridge, board_on_stand, board_in_hand)
        input("Press Enter to preview laying the cardboard in Swift.")
        preview(steps, visualizer, scene)
        if real_robot is None:
            input("Preview done. Press Enter to close Swift.")
            return
        if problems or warnings:
            print("There are warnings or problems above; check them before running on the real robot.")
        if input("Preview done. When it is safe, type yes to run it on the real robot: ").strip().lower() != "yes":
            print("You did not type yes; the real robot will not move.")
            return
        run_steps(steps, real_robot=real_robot)
        print("Board laid; the robot is back at its start pose.")
    finally:
        visualizer.stop()
        if real_robot is not None:
            real_robot.close()


if __name__ == "__main__":
    main()
