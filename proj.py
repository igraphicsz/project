"""CSC376 project: a Panda builds a block bridge between two riverbanks.

Workflow
1. Enter the coordinates of the two banks' inner-edge midpoints (Panda base
   frame; z is the bank top height). Each bank is a BANK_SIZE cube standing on
   the table and reaching away from the other bank; the banks are obstacles.
2. From the preset block size, compute automatically:
   - how many piers go between the banks: the fewest, equally spaced, that keep
     every gap (bank to pier, pier to pier) within MAX_PIER_GAP and wide enough
     for a finger;
   - how many layers each pier has (as high as the banks), with two parallel
     blocks per layer, each layer rotated 90°;
   - the placement pose and build order of every block: all piers rise together,
     one layer at a time (layer 1 of every pier, then layer 2, ...), and the deck
     goes on last. A neighbouring pier is then never taller than the layer being
     placed, so the fingers never have to reach down beside a finished pier.
3. For each block plan: a joint-space transfer at a safe height, Cartesian
   vertical descent/lift, and the gripper actions.
4. Print the layout, the checks and the total duration (the project requires
   finishing within 5 minutes). The obstacle check samples every move and
   reports anything that comes too close to the banks, the blocks or the table;
   the real robot does not run a plan with collisions.
5. With DRY_RUN=False: preview the whole build in Swift first, then type yes
   once and the real robot executes it. Type s instead of Enter to skip the
   preview, or press Ctrl+C during it to skip the rest: either way Swift jumps
   to the finished bridge.

cardboard.py then lays a cardboard deck across the banks and the piers.

Every parameter marked "MEASURE" must be measured at the station and updated.
"""

from dataclasses import dataclass
import math

import numpy as np
import roboticstoolbox as rtb
from ruckig import InputParameter, OutputParameter, Result, Ruckig
from spatialmath import SE3

from csc376_franky.motion_generator import RuckigMotionGenerator


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

# Block size [length, width, height] in metres. MEASURE.
BLOCK_L, BLOCK_W, BLOCK_H = 0.075, 0.025, 0.015

# Which pair of faces the fingers close on:
# "width":  the two long faces, holding the block across BLOCK_W. A finger then
#           goes into the gap between the two blocks of a layer, so that gap
#           must be at least FINGER_CLEARANCE (needs BLOCK_L >= 2·BLOCK_W + 2 cm).
# "length": the two short end faces, holding the block across BLOCK_L. The two
#           blocks of a layer can then sit almost touching (LAYER_GAP apart).
#           Needs BLOCK_L + 2 cm <= 8 cm, what the Franka Hand opens to.
# With 7.5 cm blocks only "width" fits in the hand (7.5 + 2 > 8). The layer gap is
# then L − 2W = 2.5 cm, so both layers cover the same 7.5 cm square.
GRIP_ACROSS = "width"

# Inner-edge midpoints of the two banks, Panda base frame [x, y, z], z = bank
# top height. MEASURE: jog the fingertips to the middle of a bank's inner top
# edge and read the TCP position.
# Each pier gets round((z - TABLE_Z) / BLOCK_H) layers of 2 blocks, so it is as
# high as the banks: 13 cm banks with 1.5 cm blocks give 9 layers (13.5 cm),
# 18 blocks per pier.
DEFAULT_BANK_A = np.array([0.4681, -0.1399, 0.13])
DEFAULT_BANK_B = np.array([0.4656, -0.5945, 0.13])

# Each bank is a cube BANK_SIZE across standing on the table, up to the z above.
# Its inner face is centred on the inner-edge midpoint and it reaches away from
# the other bank. The banks are obstacles: check_obstacles keeps the arm, the
# hand, the fingers and the carried block OBSTACLE_CLEARANCE away from them.
# MEASURE.
BANK_SIZE = 0.13

# The number of piers comes from the span: the fewest, equally spaced, that
# leave no gap (bank to pier, pier to pier) wider than MAX_PIER_GAP. Every gap
# must also be at least FINGER_CLEARANCE (a finger goes there). With 7.5 cm
# piers, 10.5 cm gives the measured 45.5 cm span 2 piers and three 10.2 cm gaps.
MAX_PIER_GAP = 0.105

# False: build only the piers, no deck blocks on top (cardboard.py lays a
# cardboard deck instead). True: a deck block centred over every gap, and the
# gaps then must be at most BLOCK_L - 2·MIN_DECK_BEARING wide.
BUILD_DECK = False

# Table height in the base frame. MEASURE.
TABLE_Z = 0.0

# Supply stacks: blocks lie flat, stacked straight up on the table, all with the
# same yaw. (x, y, yaw of the long side, number of blocks in the stack).
# Blocks are taken from the top of the first stack until it is empty, then from
# the next stack. TO DECIDE: must be reachable and out of the way of the bridge.
SUPPLY_STACKS = [
    (-0.1427, 0.5232, math.pi / 2, 6),
    (-0.0208, 0.5232, math.pi / 2, 6),
    (0.1104, 0.5230, math.pi / 2, 6),
    # MEASURE: placeholders for the other 18 blocks two 9-layer piers need, a
    # row 10.5 cm nearer the robot (3 cm between the rows).
    (-0.1427, 0.4182, math.pi / 2, 6),
    (-0.0208, 0.4182, math.pi / 2, 6),
    (0.1104, 0.4180, math.pi / 2, 6),
]

# Blocks lying under each supply stack that are never picked: they only raise
# the stack. With 1, a stack with count 6 is 7 blocks on the table and the
# gripper takes the top 6, so the fingers never come near the table.
SUPPLY_BASE_BLOCKS = 1

# How far below a block's top face the TCP (fingertip centre) goes to grasp it.
# Half a block grips it at mid-height. The finger pads reach below the TCP, so
# with a block underneath, keep this small enough that the pads stay above it.
# MEASURE with the real fingers: with thin blocks the pads may reach the block below.
GRASP_DEPTH = BLOCK_H / 2

MIN_DECK_BEARING = 0.02  # minimum length of a deck block resting on each pier it spans
FINGER_CLEARANCE = 0.02  # minimum gap wherever a finger has to go between two things (also between piers)
LAYER_GAP = 0.004        # minimum gap between the two blocks of a layer when no finger goes in it
HEIGHT_TOLERANCE = 0.005 # allowed difference between the pier top and the requested z
TRANSFER_MARGIN = 0.05   # clearance of the carried block's bottom above the built structure
PLACE_DROP = 0.002       # how far above the target the TCP stops before releasing

# Gripper (the Franka Hand opens at most 0.08 m)
GRIP_WIDTH = BLOCK_L if GRIP_ACROSS == "length" else BLOCK_W  # the size between the fingers
MAX_OPEN_WIDTH = 0.08
OPEN_WIDTH = min(GRIP_WIDTH + 0.02, MAX_OPEN_WIDTH)
# Opening when releasing a placed block. Kept small so the fingers do not hit the
# neighbouring blocks: each finger moves out (RELEASE_WIDTH - GRIP_WIDTH) / 2.
# The gripper reopens to OPEN_WIDTH only after retreating to the safe height.
# MEASURE: it must still let go of the block reliably.
RELEASE_WIDTH = min(GRIP_WIDTH + 0.006, OPEN_WIDTH)
GRIPPER_SPEED = 0.1
GRASP_FORCE = 20.0
GRASP_TOLERANCE = 0.005

# Speeds: vertical segments use the course's Cartesian planner, transfers use
# joint-space Ruckig.
CART_VEL, CART_ACC, CART_JERK = 0.05, 0.05, 0.05
JOINT_VEL_FACTOR = 0.25  # the miniPC's limit is 0.3
JOINT_ACC_FACTOR = 0.3
TIME_LIMIT = 300.0

# Obstacle check (check_obstacles). Every planned move is checked against the
# banks, the supply blocks, the blocks already placed and the table. The arm and
# the hand are the Panda model's collision capsules; the fingers are modelled
# below; the carried block moves with the TCP.
OBSTACLE_CLEARANCE = 0.02   # closest anything may come to a bank, or to any block during a transfer
CONTACT_TOLERANCE = 0.0001  # picking and placing: nothing may touch any block but the one held
# The Franka Hand's fingers in the TCP frame (the TCP is the centre of the finger
# pads; z points along the fingers). Per finger: (top, bottom) along z relative
# to the TCP and the thickness outward from its inner face, which is at half the
# opening. The pads reach FINGERTIP_BELOW_TCP past the TCP; the upper part is
# thicker. MEASURE.
FINGERTIP_BELOW_TCP = 0.0095
FINGER_WIDTH = 0.0175       # finger size along the gripper's yaw direction
FINGER_PARTS = [(-0.009, FINGERTIP_BELOW_TCP, 0.0152), (-0.045, -0.009, 0.026)]

# True: only plan and print; no Swift, no real robot.
DRY_RUN = False
RUN_ON_REAL = False  # True: run on the real robot (requires csc376_franky and a real Panda)

# Panda joint limits (the datasheet values the miniPC checks against)
JOINT_VEL_LIM = np.array([2.175] * 4 + [2.61] * 3)
JOINT_ACC_LIM = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])
JOINT_JERK_LIM = JOINT_ACC_LIM * 500.0


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

@dataclass
class Placement:
    name: str
    center: np.ndarray  # block centre [x, y, z]
    yaw: float          # direction of the block's long side


def wrap_yaw(yaw: float) -> float:
    """A block looks the same after a 180° turn about the vertical axis, so keep
    yaw in (-π/2, π/2] to minimise how far joint 7 has to turn."""

    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    return math.pi / 2 if math.isclose(yaw, -math.pi / 2) else yaw


def choose_piers(span: float, pier_half: float):
    """How many piers go between the banks, the gap on each side of each one,
    and the warnings about it.

    The piers are equally spaced, so every gap (bank to pier, pier to pier) is
    the same. Use the fewest that keep the gaps within MAX_PIER_GAP; with a deck,
    also narrow enough for a deck block centred over a gap to rest
    MIN_DECK_BEARING on both sides. A finger goes into the gaps when a cross
    layer is placed, so they must be at least FINGER_CLEARANCE.
    """

    max_gap = MAX_PIER_GAP
    if BUILD_DECK:
        max_gap = min(max_gap, BLOCK_L - 2 * MIN_DECK_BEARING)
    pier_w = 2 * pier_half
    n = 0
    while (span - n * pier_w) / (n + 1) > max_gap + 1e-9:
        n += 1
    gap = (span - n * pier_w) / (n + 1)
    warnings = []
    if gap < FINGER_CLEARANCE - 1e-9:
        warnings.append(
            f"The {gap * 100:.1f} cm gaps are less than the {FINGER_CLEARANCE * 100:.1f} cm the "
            f"fingers need: move the banks apart or together, or change MAX_PIER_GAP"
        )
    if n == 0:
        warnings.append(f"The banks are only {span * 100:.1f} cm apart, within MAX_PIER_GAP: no pier is needed")
    return n, gap, warnings


def plan_layout(bank_a: np.ndarray, bank_b: np.ndarray):
    """Return (Placements in build order, report lines, warnings, structure top height).

    The top is the highest thing built or standing, the banks included: the
    transfers must clear it.
    """

    report, warnings = [], []
    axis = bank_b[:2] - bank_a[:2]
    span = float(np.linalg.norm(axis))
    if span < 1e-6:
        raise ValueError("The two banks are at the same point")
    u = np.append(axis / span, 0.0)          # along the bridge, from bank A to bank B
    v = np.array([-u[1], u[0], 0.0])         # across the bridge
    axis_yaw = math.atan2(u[1], u[0])
    bank_z = (bank_a[2] + bank_b[2]) / 2

    if abs(bank_a[2] - bank_b[2]) > HEIGHT_TOLERANCE + 1e-9:
        warnings.append(
            f"The banks differ in height by {abs(bank_a[2] - bank_b[2]) * 100:.1f} cm; "
            f"all piers are built to the average, {bank_z * 100:.1f} cm"
        )

    # Two parallel blocks per layer, offset ±offset from the pier centre. Gripped
    # across their width, a finger goes between them, so they sit flush with the
    # pier's L×L square and the gap is L − 2W. Gripped across their length, they
    # can sit LAYER_GAP apart.
    min_gap = FINGER_CLEARANCE if GRIP_ACROSS == "width" else LAYER_GAP
    offset = max(BLOCK_L / 2 - BLOCK_W / 2, BLOCK_W / 2 + min_gap / 2)
    gap = 2 * offset - BLOCK_W
    pier_half = max(BLOCK_L / 2, offset + BLOCK_W / 2)  # half the pier's footprint
    report.append(
        f"Gripped across the {GRIP_ACROSS} ({GRIP_WIDTH * 100:.1f} cm, opening "
        f"{OPEN_WIDTH * 100:.1f} cm, release {RELEASE_WIDTH * 100:.1f} cm); layer gap {gap * 100:.1f} cm; "
        f"pier footprint {pier_half * 200:.1f} cm square"
    )
    if GRIP_WIDTH + 0.02 > MAX_OPEN_WIDTH:
        warnings.append(
            f"The gripper must open to {(GRIP_WIDTH + 0.02) * 100:.1f} cm but opens to at most "
            f"{MAX_OPEN_WIDTH * 100:.0f} cm: grip across the other side"
        )
    if gap < min_gap - 1e-9:
        warnings.append(f"Layer gap {gap * 100:.1f} cm is less than the {min_gap * 100:.1f} cm needed")
    if offset > BLOCK_L / 2:
        warnings.append(
            "The blocks of a layer are farther apart than a block is long: "
            "the layer above does not reach their centres"
        )

    # The piers stand between the banks, equally spaced.
    n_piers, support_gap, spacing_warnings = choose_piers(span, pier_half)
    warnings += spacing_warnings
    pier_centers = []
    for k in range(n_piers):
        c = bank_a + u * ((k + 1) * support_gap + (2 * k + 1) * pier_half)
        c[2] = bank_z
        pier_centers.append(c)
    report.append(
        f"Banks: {BANK_SIZE * 100:.0f} cm cubes, inner faces {span * 100:.1f} cm apart -> {n_piers} pier(s), "
        f"{support_gap * 100:.1f} cm between neighbouring supports (bank or pier)"
    )

    pier_base = TABLE_Z
    n_layers = max(1, round((bank_z - pier_base) / BLOCK_H))
    pier_top = pier_base + n_layers * BLOCK_H
    report.append(
        f"Bank top {bank_z * 100:.1f} cm, pier {n_layers} layer(s), pier top {pier_top * 100:.1f} cm"
    )
    if abs(pier_top - bank_z) > HEIGHT_TOLERANCE + 1e-9:
        warnings.append(
            f"Pier top differs from the bank top by {(pier_top - bank_z) * 100:+.1f} cm "
            f"(the piers are whole layers of {BLOCK_H * 100:.1f} cm)"
        )

    # Layer by layer across all piers: layer 1 of every pier, then layer 2, ...
    # The pier order is reversed on every other layer so the arm does not have
    # to travel back to the first pier at the start of each layer.
    placements: list[Placement] = []
    for layer in range(n_layers):
        # The top layer runs across the bridge axis, so each deck end rests on its own cross block
        across = (n_layers - 1 - layer) % 2 == 0
        dirn = v if across else u     # direction of the blocks' long side
        side = u if across else v     # direction the two blocks are offset in
        z = pier_base + (layer + 0.5) * BLOCK_H
        yaw = wrap_yaw(math.atan2(dirn[1], dirn[0]))
        order = list(range(len(pier_centers)))
        if layer % 2 == 1:
            order.reverse()
        for k in order:
            for s, tag in ((-1, "a"), (1, "b")):
                c = pier_centers[k] + side * (s * offset)
                c[2] = z
                placements.append(Placement(f"pier{k + 1}-L{layer + 1}{tag}", c, yaw))

    # The deck goes on last: one block centred over each gap (bank to pier and
    # pier to pier), along the bridge.
    top = pier_top
    if BUILD_DECK:
        bearing = (BLOCK_L - support_gap) / 2
        report.append(f"{n_piers + 1} deck block(s), each resting {bearing * 100:.1f} cm on both sides")
        if bearing < 0.005:
            warnings.append(f"Deck blocks rest only {bearing * 100:.1f} cm on each side: they will fall")
        elif bearing < MIN_DECK_BEARING - 1e-9:
            warnings.append(f"Deck blocks rest only {bearing * 100:.1f} cm on each side (less than {MIN_DECK_BEARING * 100:.0f} cm)")
        deck_z = pier_top + BLOCK_H / 2
        for i in range(n_piers + 1):
            c = bank_a + u * (i * (support_gap + 2 * pier_half) + support_gap / 2)
            c[2] = deck_z
            placements.append(Placement(f"deck{i + 1}", c, wrap_yaw(axis_yaw)))
        top = pier_top + BLOCK_H
    else:
        report.append("BUILD_DECK = False: piers only, no deck blocks (cardboard.py lays a cardboard deck)")

    n_supply = sum(stack[3] for stack in SUPPLY_STACKS)
    report.append(f"{len(placements)} blocks needed, {n_supply} in the supply stacks")
    if len(placements) > n_supply:
        warnings.append(
            f"{len(placements)} blocks are needed but the supply stacks hold only {n_supply}: "
            f"add {len(placements) - n_supply} more to SUPPLY_STACKS (and to the table)"
        )
    if GRASP_DEPTH > BLOCK_H:
        warnings.append("GRASP_DEPTH is more than a block high: the fingers would reach the block below")

    return placements, report, warnings, max(top, bank_a[2], bank_b[2])


# ---------------------------------------------------------------------------
# Motion planning
# ---------------------------------------------------------------------------

def grip_yaw(block_yaw: float) -> float:
    """Gripper yaw for a block with this yaw. tcp_pose closes the fingers
    perpendicular to its yaw, i.e. across BLOCK_W when it equals the block's
    yaw; to close them along the block's length the gripper turns 90°."""

    if GRIP_ACROSS == "length":
        return wrap_yaw(block_yaw + math.pi / 2)
    return wrap_yaw(block_yaw)


def tcp_pose(position: np.ndarray, yaw: float) -> SE3:
    """Gripper pointing straight down; the fingers close perpendicular to yaw,
    i.e. across the block's width."""

    return SE3.Trans(position) * SE3.Rz(yaw) * SE3.Rx(math.pi)


def solve_ik(panda: rtb.Robot, pose: SE3, seed: np.ndarray) -> np.ndarray:
    """Joint positions for a waypoint, kept close to a standard elbow-up configuration.

    The Panda has 7 joints (it is redundant). Solving IK only from the previous
    pose lets the configuration drift into odd ones (joints 1 and 3 cancelling
    each other); after that, even a purely vertical end-effector move turns the
    joints fast enough for the miniPC to refuse it. So seed with "qr turned
    towards the target" and keep the solution closest to that configuration.
    """

    nominal = np.array(panda.qr, dtype=float)
    nominal[0] = math.atan2(pose.t[1], pose.t[0])
    seeds = []
    for sign in (1, -1):
        s = nominal.copy()
        yaw = math.atan2(pose.R[1, 0], pose.R[0, 0])
        s[6] = np.clip(math.pi / 4 + sign * (nominal[0] - yaw), -2.8, 2.8)
        seeds.append(s)
    seeds.append(np.asarray(seed, dtype=float))

    best = None
    for s in seeds:
        sol = panda.ikine_LM(pose, q0=s, tol=1e-12, method="sugihara", k=1e-4, slimit=1)
        if not sol.success:
            continue
        cost = np.linalg.norm(sol.q[:6] - nominal[:6])
        if best is None or cost < best[0]:
            best = (cost, np.asarray(sol.q))
    if best is None:
        raise RuntimeError(f"No IK solution for {np.round(pose.t, 3)}: the target may be out of reach")
    return best[1]


def joint_trajectory(q0: np.ndarray, q1: np.ndarray, dt: float = 0.01):
    """Joint-space Ruckig trajectory, used for long transfers (avoids the
    problems of interpolating rotation vectors)."""

    otg = Ruckig(7, dt)
    inp, out = InputParameter(7), OutputParameter(7)
    inp.current_position = list(q0)
    inp.current_velocity = [0.0] * 7
    inp.current_acceleration = [0.0] * 7
    inp.target_position = list(q1)
    inp.target_velocity = [0.0] * 7
    inp.target_acceleration = [0.0] * 7
    inp.max_velocity = list(JOINT_VEL_LIM * JOINT_VEL_FACTOR)
    inp.max_acceleration = list(JOINT_ACC_LIM * JOINT_ACC_FACTOR)
    inp.max_jerk = list(JOINT_JERK_LIM * JOINT_ACC_FACTOR)
    traj = [np.array(q0, dtype=float)]
    res = Result.Working
    while res == Result.Working:
        res = otg.update(inp, out)
        if res not in (Result.Working, Result.Finished):
            raise RuntimeError(f"Ruckig joint planning failed: {res}")
        traj.append(np.array(out.new_position))
        out.pass_to_input(inp)
    return traj, dt


def vertical_trajectory(panda, gen: RuckigMotionGenerator, q0: np.ndarray, z: float):
    """Move straight up or down to height z, keeping the current orientation
    (a Cartesian straight line, so the block goes in and out vertically).

    The target orientation is taken from the start pose's fkine itself, so the
    two rotation vectors cannot differ in sign and flip the interpolation.
    """

    start = panda.fkine(q0)
    target = SE3.Rt(start.R, np.array([start.t[0], start.t[1], z]))
    cart, dt = gen.calculate_cartesian_pose_trajectory(
        start, target, CART_VEL, CART_ACC, CART_JERK
    )
    return gen.cartesian_pose_to_joint_trajectory(panda, q0, cart), dt


@dataclass
class Step:
    label: str
    kind: str                 # "move" | "open" | "grasp"
    q_traj: list | None = None
    dt: float = 0.0
    width: float = 0.0
    force: float = GRASP_FORCE  # grasp only
    # For check_obstacles: "transfer" (joint-space, high up), "pick" or "place"
    # (next to the blocks), "release"; and which block (index in the build
    # order) the step belongs to.
    phase: str = ""
    block: int = -1

    @property
    def duration(self) -> float:
        if self.kind == "move":
            return (len(self.q_traj) - 1) * self.dt
        return 1.0  # rough estimate for a gripper action; MEASURE


def supply_picks():
    """Where each supply block is, in the order they are picked.

    Returns a list of (x, y, yaw, top_z): top_z is the height of that block's
    top face. Each stack is emptied from the top down before the next one, so
    every pick is a little lower than the one before it on the same stack.
    """

    picks = []
    for sx, sy, syaw, count in SUPPLY_STACKS:
        for remaining in range(count, 0, -1):
            picks.append((sx, sy, syaw, TABLE_Z + (SUPPLY_BASE_BLOCKS + remaining) * BLOCK_H))
    return picks


def supply_base_poses():
    """Centre poses of the base blocks under each stack (never picked)."""

    return [
        SE3.Trans(sx, sy, TABLE_Z + (i + 0.5) * BLOCK_H) * SE3.Rz(wrap_yaw(syaw))
        for sx, sy, syaw, _ in SUPPLY_STACKS
        for i in range(SUPPLY_BASE_BLOCKS)
    ]


def supply_top():
    """Height of the tallest supply stack, base blocks included, before any block is taken."""

    return TABLE_Z + (
        SUPPLY_BASE_BLOCKS + max((stack[3] for stack in SUPPLY_STACKS), default=0)
    ) * BLOCK_H


def safe_height(structure_top):
    """TCP height for transfers: the carried block's bottom clears both the
    bridge and the supply stacks by TRANSFER_MARGIN."""

    tallest = max(structure_top, supply_top())
    # The TCP sits GRASP_DEPTH below the carried block's top, so the block's
    # bottom is BLOCK_H - GRASP_DEPTH below the TCP.
    return tallest + (BLOCK_H - GRASP_DEPTH) + TRANSFER_MARGIN


def plan_build(panda, placements, structure_top, q_start):
    gen = RuckigMotionGenerator()
    safe_z = safe_height(structure_top)
    steps: list[Step] = [Step("open gripper", "open", width=OPEN_WIDTH)]
    q = np.asarray(q_start, dtype=float)

    jobs = list(zip(placements, supply_picks()))
    for k, (placement, (sx, sy, syaw, top_z)) in enumerate(jobs):
        pick_z = top_z - GRASP_DEPTH
        pick_yaw = grip_yaw(syaw)
        name = placement.name

        q_above = solve_ik(panda, tcp_pose(np.array([sx, sy, safe_z]), pick_yaw), q)
        traj, dt = joint_trajectory(q, q_above)
        steps.append(Step(f"{name}: move above supply", "move", traj, dt, phase="transfer", block=k))
        q = traj[-1]

        traj, dt = vertical_trajectory(panda, gen, q, pick_z)
        steps.append(Step(f"{name}: descend to pick", "move", traj, dt, phase="pick", block=k))
        q = traj[-1]
        steps.append(Step(f"{name}: grasp", "grasp", width=GRIP_WIDTH, phase="grasp", block=k))

        traj, dt = vertical_trajectory(panda, gen, q, safe_z)
        steps.append(Step(f"{name}: lift", "move", traj, dt, phase="pick", block=k))
        q = traj[-1]

        above = placement.center.copy()
        above[2] = safe_z
        q_above = solve_ik(panda, tcp_pose(above, grip_yaw(placement.yaw)), q)
        traj, dt = joint_trajectory(q, q_above)
        steps.append(Step(f"{name}: transfer above place pose", "move", traj, dt, phase="transfer", block=k))
        q = traj[-1]

        # The TCP holds the block GRASP_DEPTH below its top face, so for the
        # block's centre to land on placement.center the TCP stops this high.
        place_z = placement.center[2] + BLOCK_H / 2 - GRASP_DEPTH
        traj, dt = vertical_trajectory(panda, gen, q, place_z + PLACE_DROP)
        steps.append(Step(f"{name}: descend to place", "move", traj, dt, phase="place", block=k))
        q = traj[-1]
        # Open only a little, so the fingers do not hit the neighbouring blocks.
        steps.append(Step(f"{name}: release", "open", width=RELEASE_WIDTH, phase="release", block=k))

        traj, dt = vertical_trajectory(panda, gen, q, safe_z)
        steps.append(Step(f"{name}: retreat", "move", traj, dt, phase="place", block=k))
        q = traj[-1]

        if RELEASE_WIDTH < OPEN_WIDTH and k < len(jobs) - 1:
            # Clear of everything now: open fully for the next pick.
            steps.append(Step(f"{name}: open for the next block", "open", width=OPEN_WIDTH, block=k))

    return steps


def check_steps(steps):
    """Pre-check against the miniPC's rules, to catch trajectories it would refuse."""

    problems = []
    for st in steps:
        if st.kind != "move":
            continue
        q = np.asarray(st.q_traj)
        step = np.abs(np.diff(q, axis=0))
        if step.max() > 0.025:
            problems.append(f"{st.label}: joint jump of {step.max():.3f} rad between points (IK flip?)")
        vel = step / st.dt
        if (vel > 0.3 * JOINT_VEL_LIM).any():
            problems.append(f"{st.label}: joint velocity above the miniPC limit")
    return problems


# ---------------------------------------------------------------------------
# Obstacle check
# ---------------------------------------------------------------------------

@dataclass
class Box:
    """An upright box: centre [x, y, z], yaw about z, half sizes along its own axes."""

    name: str
    center: np.ndarray
    yaw: float
    half: np.ndarray


def bank_boxes(bank_a, bank_b):
    """The two banks: BANK_SIZE across, from the table up to each bank's z, each
    reaching away from the other bank from its inner-edge midpoint."""

    u = np.asarray(bank_b[:2], dtype=float) - np.asarray(bank_a[:2], dtype=float)
    u = u / np.linalg.norm(u)  # from bank A towards bank B
    yaw = math.atan2(u[1], u[0])
    boxes = []
    for name, edge, outward in (("bank A", bank_a, -u), ("bank B", bank_b, u)):
        height = edge[2] - TABLE_Z
        if height <= 0:
            continue
        xy = np.asarray(edge[:2], dtype=float) + outward * BANK_SIZE / 2
        boxes.append(Box(name, np.array([xy[0], xy[1], TABLE_Z + height / 2]), yaw,
                         np.array([BANK_SIZE / 2, BANK_SIZE / 2, height / 2])))
    return boxes


def block_box(name, center, yaw):
    return Box(name, np.asarray(center, dtype=float), yaw, np.array([BLOCK_L, BLOCK_W, BLOCK_H]) / 2)


def table_box():
    return Box("the table", np.array([0.0, 0.0, TABLE_Z - 0.5]), 0.0, np.array([5.0, 5.0, 0.5]))


def supply_boxes():
    """(the supply blocks in pick order, the base blocks under the stacks)."""

    picks = [block_box("a supply block", (x, y, top - BLOCK_H / 2), yaw) for x, y, yaw, top in supply_picks()]
    base = [
        block_box("a supply base block", (sx, sy, TABLE_Z + (i + 0.5) * BLOCK_H), syaw)
        for sx, sy, syaw, _ in SUPPLY_STACKS
        for i in range(SUPPLY_BASE_BLOCKS)
    ]
    return picks, base


def signed_distances(points, boxes):
    """Distance [m] from each point to each box, negative inside: len(points) x len(boxes)."""

    centre = np.array([b.center for b in boxes])
    half = np.array([b.half for b in boxes])
    yaw = np.array([b.yaw for b in boxes])
    c, s = np.cos(yaw), np.sin(yaw)
    d = points[:, None, :] - centre[None, :, :]
    local = np.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c, d[..., 2]], axis=-1)
    q = np.abs(local) - half[None]
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def held_block_points():
    """Points on the carried block, in the TCP frame (z along the fingers)."""

    hx, hy = (BLOCK_L / 2, BLOCK_W / 2) if GRIP_ACROSS == "width" else (BLOCK_W / 2, BLOCK_L / 2)
    zc = BLOCK_H / 2 - GRASP_DEPTH  # the block's centre, past the TCP along z
    g = np.meshgrid(np.linspace(-hx, hx, 5), np.linspace(-hy, hy, 3),
                    np.linspace(zc - BLOCK_H / 2, zc + BLOCK_H / 2, 3))
    return np.stack([a.ravel() for a in g], axis=1)


class RobotModel:
    """Points (with radii) covering the arm, the hand, the fingers and what the hand holds."""

    TCP_OFFSET = 0.1034  # the TCP is this far along the hand frame's z axis

    def __init__(self, panda, held=None, held_name="held block"):
        """held: points on the held object in the TCP frame (by default a block,
        held as plan_build holds it)."""

        import spatialgeometry as sg

        self.panda = panda
        self.parts = ("arm", "hand", "fingers", held_name)
        hand = panda.grippers[0].links[0]
        self.hand_index = hand.number
        # (fkine_all index, points in that link's frame, radius, part, checked against the table)
        self.capsules = []
        for link in list(panda.links)[1:] + [hand]:  # links[0] is the fixed base
            cylinders = [s for s in link.collision if isinstance(s, sg.Cylinder)]
            if link is hand:
                cylinders = cylinders[:1]  # the hand's body; the fingers are modelled below
            for cyl in cylinders:
                n = max(2, math.ceil(cyl.length / 0.02) + 1)
                local = np.stack([np.zeros(n), np.zeros(n), np.linspace(-cyl.length / 2, cyl.length / 2, n), np.ones(n)])
                pts = (np.asarray(cyl._T_reference) @ local)[:3].T
                part = 1 if link is hand else 0
                # The base column (link 1) stands on the table: not checked against it.
                self.capsules.append((link.number, pts, cyl.radius, part, link.number > 2))
        self._fingers = {}
        self.held = held_block_points() if held is None else np.asarray(held, dtype=float)

    def fingers(self, width):
        if width not in self._fingers:
            pts = []
            for top, bottom, thick in FINGER_PARTS:
                zs = np.linspace(top, bottom, max(2, math.ceil((bottom - top) / 0.01) + 1))
                for side in (1.0, -1.0):
                    for x in np.linspace(-FINGER_WIDTH / 2, FINGER_WIDTH / 2, 3):
                        for y in np.linspace(width / 2, width / 2 + thick, 3):
                            pts.extend((x, side * y, z) for z in zs)
            self._fingers[width] = np.array(pts)
        return self._fingers[width]

    def points(self, q, width, holding):
        """World points, their radii, their part (index into self.parts), and
        which of them are checked against the table."""

        frames = self.panda.fkine_all(q).A
        pts, radii, parts, table = [], [], [], []
        for index, local, radius, part, on_table in self.capsules:
            F = frames[index]
            pts.append(local @ F[:3, :3].T + F[:3, 3])
            radii.append(np.full(len(local), radius))
            parts.append(np.full(len(local), part))
            table.append(np.full(len(local), on_table))
        H = frames[self.hand_index]
        R, t = H[:3, :3], H[:3, 3] + H[:3, 2] * self.TCP_OFFSET  # the TCP
        tcp_parts = [(self.fingers(width), 2)] + ([(self.held, 3)] if holding else [])
        for local, part in tcp_parts:
            pts.append(local @ R.T + t)
            radii.append(np.zeros(len(local)))
            parts.append(np.full(len(local), part))
            table.append(np.ones(len(local), dtype=bool))
        return np.concatenate(pts), np.concatenate(radii), np.concatenate(parts), np.concatenate(table)


def sample_indices(n, every):
    """Every `every`-th point of an n-point trajectory, and its last point."""

    return sorted(set(range(0, n, every)) | {n - 1})


class ClearanceLog:
    """Collects what came closer than allowed to what, and how close each bank came."""

    def __init__(self, banks):
        self.banks = banks
        self.too_close = {}  # (what the step does, part, obstacle) -> [distance, need, first step, steps]
        self.closest = {b.name: (np.inf, "", "") for b in banks}

    def record(self, label, d, parts, part_names, obstacles, need, closest_parts=None):
        """d: distances (points x obstacles), the banks first. need: the
        clearance each part needs from each obstacle (parts x obstacles).
        closest_parts: the parts counted in the closest-to-each-bank report."""

        for part in np.unique(parts):
            lowest = d[parts == part].min(axis=0)
            if closest_parts is None or part in closest_parts:
                for j, box in enumerate(self.banks):
                    if lowest[j] < self.closest[box.name][0]:
                        self.closest[box.name] = (lowest[j], part_names[part], label)
            for j in np.flatnonzero(lowest < need[part]):
                key = (label.split(": ", 1)[-1], part_names[part], obstacles[j].name)
                entry = self.too_close.setdefault(key, [np.inf, need[part][j], label, set()])
                entry[0] = min(entry[0], lowest[j])
                entry[3].add(label)

    def problems(self):
        out = []
        for (what, part, obstacle), (dist, needed, first, labels) in self.too_close.items():
            if abs(dist) < 5e-5:
                how = "touching"
            elif dist < 0:
                how = f"overlapping by {-dist * 1000:.1f} mm"
            else:
                how = f"only {dist * 1000:.1f} mm apart"
            out.append(
                f"{what}: {part} vs {obstacle}: {how} (need >= {needed * 1000:.1f} mm), "
                f"{len(labels)} step(s), first '{first}'"
            )
        return out

    def report(self):
        return [
            f"Closest to {name}: {dist * 100:.1f} cm ({part}, '{label}')"
            for name, (dist, part, label) in self.closest.items()
        ]


def check_obstacles(panda, steps, placements, bank_a, bank_b, every=3):
    """Check every planned move for collisions with the banks, the blocks and the table.

    During transfers everything must stay OBSTACLE_CLEARANCE away from the banks
    and the blocks. While picking and placing (the vertical moves) the banks
    still need OBSTACLE_CLEARANCE, and nothing may touch a block other than the
    one held. Returns (problems, report lines).
    """

    model = RobotModel(panda)
    banks = bank_boxes(bank_a, bank_b)
    table = table_box()
    supply, base = supply_boxes()
    on_table = list(range(len(supply)))  # supply blocks still in their stacks
    placed = []
    width, holding = OPEN_WIDTH, False
    log = ClearanceLog(banks)

    for st in steps:
        if st.kind == "grasp":
            if st.block in on_table:
                on_table.remove(st.block)
            width, holding = st.width, True
            continue
        if st.kind == "open":
            if st.phase == "release" and holding:
                p = placements[st.block]
                placed.append(block_box("a placed block", p.center, p.yaw))
            width, holding = st.width, False
            continue

        stacked = [supply[i] for i in on_table] + base
        blocks = stacked + placed
        obstacles = banks + blocks + [table]
        near = CONTACT_TOLERANCE
        row = np.array([OBSTACLE_CLEARANCE] * len(banks)
                       + [OBSTACLE_CLEARANCE if st.phase == "transfer" else near] * len(blocks) + [near])
        need = np.tile(row, (len(model.parts), 1))
        for i in sample_indices(len(st.q_traj), every):
            pts, radii, parts, on_tbl = model.points(st.q_traj[i], width, holding)
            d = signed_distances(pts, obstacles) - radii[:, None]
            d[~on_tbl, -1] = np.inf
            if st.phase == "pick":
                # The held block has just come off the stack it stood on.
                held = parts == 3
                d[np.ix_(held, np.arange(len(banks), len(banks) + len(stacked)))] = np.inf
                d[held, -1] = np.inf
            log.record(st.label, d, parts, model.parts, obstacles, need)
    return log.problems(), log.report()


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

class BuildScene:
    """Draws the banks, the supply stacks and the blocks in Swift, and moves the
    blocks with the gripper during the preview. Preview only: none of this is
    sent to the real robot."""

    BANK_COLOR = (0.55, 0.45, 0.35)
    SUPPLY_COLOR = (0.6, 0.6, 0.6)
    CARRIED_COLOR = (0.9, 0.6, 0.2)
    PLACED_COLOR = (0.2, 0.6, 0.9)

    def __init__(self, panda, visualizer, bank_a, bank_b, placements):
        import spatialgeometry as sg

        self._sg = sg
        self.panda = panda
        self.visualizer = visualizer
        self.placements = placements
        self.blocks = []     # one per supply pick, in pick order
        self.n_grasped = 0
        self.carried = None  # (block, offset from the TCP) while held
        try:
            self._add_banks(bank_a, bank_b)
            for sx, sy, syaw, top_z in supply_picks():
                pose = SE3.Trans(sx, sy, top_z - BLOCK_H / 2) * SE3.Rz(wrap_yaw(syaw))
                self.blocks.append(self._box([BLOCK_L, BLOCK_W, BLOCK_H], pose, self.SUPPLY_COLOR))
            for pose in supply_base_poses():
                self._box([BLOCK_L, BLOCK_W, BLOCK_H], pose, self.SUPPLY_COLOR)
            visualizer.set_trajectory_callback(self._follow)
            self.ok = True
        except Exception as error:
            print(f"Could not draw the blocks in Swift ({error}); previewing the robot only.")
            self.ok = False

    def _box(self, scale, pose, color):
        box = self._sg.Cuboid(scale=scale, pose=pose, color=color)
        self.visualizer.env.add(box)
        return box

    def _add_banks(self, bank_a, bank_b):
        # The same boxes check_obstacles keeps the robot away from.
        for box in bank_boxes(bank_a, bank_b):
            self._box(list(2 * box.half), SE3.Trans(box.center) * SE3.Rz(box.yaw), self.BANK_COLOR)

    def _tcp(self):
        return self.panda.fkine(self.visualizer.q)

    def _follow(self, _index):
        if self.carried is not None:
            block, offset = self.carried
            block.T = (self._tcp() * offset).A

    def after_step(self, st):
        """Update the blocks after a gripper step of the preview."""

        if not self.ok:
            return
        if st.kind == "grasp" and self.n_grasped < len(self.blocks):
            block = self.blocks[self.n_grasped]
            self.n_grasped += 1
            block.color = self.CARRIED_COLOR
            self.carried = (block, self._tcp().inv() * SE3(block.T))
        elif st.kind == "open" and self.carried is not None:
            # Released PLACE_DROP above the target: let it drop straight down.
            block, _ = self.carried
            block.T = (SE3.Trans(0, 0, -PLACE_DROP) * SE3(block.T)).A
            block.color = self.PLACED_COLOR
            self.carried = None


def run_steps(steps, visualizer=None, real_robot=None, scene=None):
    for st in steps:
        print(("[real] " if real_robot else "[preview] ") + st.label)
        if st.kind == "move":
            if real_robot:
                real_robot.run_joint_trajectory(st.q_traj, st.dt)
            else:
                visualizer.run_joint_trajectory(st.q_traj, st.dt)
        elif real_robot is None:
            visualizer.move_gripper(st.width, GRIPPER_SPEED)
            if scene is not None:
                scene.after_step(st)
        elif st.kind == "open":
            real_robot.gripper.move(st.width, GRIPPER_SPEED)
        else:
            ok = real_robot.gripper.grasp(
                width=st.width,
                speed=GRIPPER_SPEED,
                force=st.force,
                epsilon_inner=GRASP_TOLERANCE,
                epsilon_outer=GRASP_TOLERANCE,
            )
            if not ok:
                raise RuntimeError(f"{st.label}: the gripper did not grasp the block; stopping the build")


def skip_preview(steps, visualizer, scene):
    """Shows the end of these steps in Swift at once, without animating them:
    the robot jumps to the end of each move and the blocks are placed as the
    preview would place them."""

    for st in steps:
        if st.kind == "move":
            visualizer.run_joint_trajectory(st.q_traj[-1:], 0.0)
        else:
            visualizer.rtb_robot_model.grippers[0].q = [st.width / 2] * 2
            scene.after_step(st)


def run_preview(steps, visualizer, scene):
    """Animates the build in Swift. Ctrl+C skips the rest of it: the preview
    jumps to the finished bridge."""

    done = 0
    try:
        for st in steps:
            run_steps([st], visualizer=visualizer, scene=scene)
            done += 1
    except KeyboardInterrupt:
        print("\nPreview skipped; showing the finished bridge.")
        skip_preview(steps[done:], visualizer, scene)


def read_point(prompt: str, default: np.ndarray) -> np.ndarray:
    text = input(f"{prompt} x y z (metres, Enter for default {default.tolist()}): ").strip()
    if not text:
        return default.copy()
    values = [float(t) for t in text.replace(",", " ").split()]
    if len(values) != 3:
        raise ValueError("Expected 3 numbers: x y z")
    return np.array(values)


def main() -> None:
    np.set_printoptions(precision=3, suppress=True)
    bank_a = read_point("Bank A inner-edge midpoint", DEFAULT_BANK_A)
    bank_b = read_point("Bank B inner-edge midpoint", DEFAULT_BANK_B)

    placements, report, warnings, top = plan_layout(bank_a, bank_b)
    print("\n== Layout ==")
    for line in report:
        print(" ", line)
    for p in placements:
        print(f"  {p.name:<10} centre {p.center}  yaw {math.degrees(p.yaw):6.1f}°")
    for w in warnings:
        print("  [warning]", w)

    panda = rtb.models.Panda()
    real_robot = None
    if RUN_ON_REAL and not DRY_RUN:
        from csc376_franky import FrankaJointTrajectoryController

        real_robot = FrankaJointTrajectoryController()
        q_start = real_robot.get_current_joint_positions()
    else:
        q_start = panda.qr

    print("\n== Motion plan ==")
    steps = plan_build(panda, placements, top, q_start)
    total = sum(st.duration for st in steps)
    n_blocks = min(len(placements), len(supply_picks()))
    print(f"  {n_blocks} blocks, {len(steps)} steps, about {total:.0f} s (limit {TIME_LIMIT:.0f} s)")
    for problem in check_steps(steps):
        print("  [problem]", problem)
    if total > TIME_LIMIT:
        print("  [problem] Too slow: raise JOINT_VEL_FACTOR / CART_VEL, or lower the safe height")

    print("\n== Obstacle check ==")
    print(f"  Banks: {BANK_SIZE * 100:.0f} cm cubes; transfers at TCP height {safe_height(top) * 100:.1f} cm")
    collisions, clearance = check_obstacles(panda, steps, placements, bank_a, bank_b)
    for line in clearance:
        print(" ", line)
    for problem in collisions:
        print("  [collision]", problem)
    if not collisions:
        print("  No collisions found")

    if DRY_RUN:
        return

    from csc376_franky.visualizer import RtbVisualizer

    visualizer = RtbVisualizer(panda, q_start, real_robot=real_robot)
    try:
        scene = BuildScene(panda, visualizer, bank_a, bank_b, placements)
        answer = input("Press Enter to preview the whole build in Swift (Ctrl+C during it skips the rest), "
                       "or type s to skip it: ").strip().lower()
        if answer == "s":
            print("Preview skipped; showing the finished bridge.")
            skip_preview(steps, visualizer, scene)
        else:
            run_preview(steps, visualizer, scene)
        if real_robot is None:
            input("Preview done. Press Enter to close Swift.")
            return
        if collisions:
            print("The obstacle check found collisions (see [collision] above); "
                  "the real robot will not run this plan. Fix them first.")
            return
        if input("Preview done. When it is safe, type yes to run it on the real robot: ").strip().lower() != "yes":
            print("You did not type yes; the real robot will not move.")
            return
        # The real robot must start from the pose the preview started from:
        # do not touch the robot during the preview.
        run_steps(steps, real_robot=real_robot)
        print("Build complete; the robot has withdrawn.")
    finally:
        visualizer.stop()
        if real_robot is not None:
            real_robot.close()


if __name__ == "__main__":
    main()
