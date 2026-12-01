"""Genetic search for a pose containing three angles per leg."""

import numpy as np


# Read each chromosome in blocks of three angles, one block for each leg.
# This order follows the coursework model and is also used for the CSV headers.
LEG_ORDER = ("L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1")
# A fixed seed gives repeatable searches with the same inputs and NumPy setup.
SEED = 33174

# Once there is a nearby pose, a shorter search can track the next small movement.
# The first search uses more candidates, more generations and wider angle changes
# because it starts from a standing pose.
FOLLOW_SETTINGS = {
    "population": 89,
    "generations": 95,
    # The lecture gives 60-70% as a typical crossover range. Here each pair has a 65% chance.
    "crossover_rate": 0.65,
    # Each angle has an independent 8% chance of mutation, or 1.92 mutation attempts
    # per 24-angle child on average. This is the baseline used in the operator trials.
    "mutation_rate": 0.08,
    # Maximum mutation is 0.6% of that joint's allowed range for these follow-up poses.
    # The chance of a mutation and the size of a mutation are separate settings.
    "mutation_size": 0.006,
    # The nearby starting candidates can move up to 0.8% of each joint's range.
    "start_spread": 0.008,
}
FIRST_SETTINGS = dict(
    FOLLOW_SETTINGS, population=121, generations=260, mutation_size=0.024, start_spread=0.075
)


def pose_fitness(poses, target, previous_pose, foot_positions, floor, continuity_weight):
    """Reward target tracking, floor clearance and small changes from the last pose."""
    # poses has one row per candidate and 24 columns. The geometry function gives
    # eight XYZ foot positions per candidate, so feet has shape (candidates, 8, 3).
    # Each candidate is compared with the same eight target feet for this frame.
    feet = foot_positions(poses)
    foot_error = feet - target
    # Sum squared X, Y and Z differences per foot, then average over the eight feet.
    tracking_error = np.mean(np.sum(foot_error ** 2, axis=2), axis=1)
    # A foot above the floor has zero penetration. Squaring gives larger misses
    # more influence as they get deeper.
    below_floor = np.maximum(floor - feet[:, :, 2], 0)
    floor_error = np.mean(below_floor ** 2, axis=1)
    # Similar foot positions can come from different angles. This term favours
    # the solution that keeps the joints close to the previous pose.
    joint_change = np.mean((poses - previous_pose) ** 2, axis=1)
    # Foot tracking is the main objective. The factor of five gives below-floor
    # error extra weight. The smaller continuity weight encourages smooth motion.
    # These weights are design settings for this gait.
    total_error = tracking_error + 5 * floor_error + continuity_weight * joint_change
    # Convert a cost we want to minimise into a score we want to maximise.
    # Zero error scores 1. Increasing any error lowers the fitness.
    return 1 / (1 + total_error)


def next_population(population, fitness, best, limits, settings, rng):
    """Select parents, cross each pair, mutate the children and preserve one elite."""
    lower, upper = limits
    count, joint_count = population.shape
    # Make complete parent pairs. One slot in the next generation belongs to the elite.
    # An even population produces one extra child, which is trimmed below.
    parent_count = 2 * (count // 2)
    first_choices = rng.integers(count, size=parent_count)
    second_choices = rng.integers(count - 1, size=parent_count)
    children = np.empty((parent_count, joint_count))

    # Two-way tournament selection. Run a fresh contest for each parent slot,
    # so a fit candidate can win more than once across the generation.
    for child, (first, second) in enumerate(zip(first_choices, second_choices)):
        # The second draw has one fewer possible value. Skip the first index to
        # make sure the contestants are two different candidates.
        if second >= first:
            second += 1
        winner = first if fitness[first] >= fitness[second] else second
        children[child] = population[winner]

    # Single-point crossover. Choose one cut for a pair and exchange both tails.
    pair_count = parent_count // 2
    cuts = 3 * rng.integers(1, joint_count // 3, size=pair_count)
    crossing = rng.random(pair_count) < settings["crossover_rate"]
    for pair, cut in enumerate(cuts):
        if crossing[pair]:
            # Cut at positions 3, 6, ..., 21 so a child inherits all three angles
            # of a leg from one parent. Those angles interact to position its foot.
            first = 2 * pair
            second = first + 1
            # Save the first tail before assigning over it.
            first_tail = children[first, cut:].copy()
            children[first, cut:] = children[second, cut:]
            children[second, cut:] = first_tail

    # Leave one population slot for elitism, then select angles to mutate.
    children = children[:count - 1]
    mutate = rng.random(children.shape) < settings["mutation_rate"]
    changes = rng.uniform(-1, 1, children.shape) * settings["mutation_size"] * (upper - lower)
    # Each selected joint moves by a random amount, up or down. Scaling by its
    # permitted range makes the size of the nudge relative to that joint's travel.
    # Mutation can introduce angle values that neither parent already had.
    for child, joint in np.argwhere(mutate):
        children[child, joint] += changes[child, joint]
    children = np.clip(children, lower, upper)
    # Copy the best parent unchanged so its fitness is preserved in the next generation.
    return np.vstack((population[best], children))


def search_pose(target, previous_pose, foot_positions, limits, floor, settings, seed,
                *, existing_pose=None, continuity_weight=0.003):
    # One search solves one target pose. The first argument describes where the
    # feet should go. Each chromosome is a guess at the angles that put them there.
    lower, upper = limits
    rng = np.random.default_rng(seed)
    count = settings["population"]
    population = rng.uniform(lower, upper, size=(count, len(lower)))

    # Keep about 80% of candidates near the last pose, because the targets move a
    # small amount each frame. The remaining candidates sample the full joint ranges.
    nearby = int(0.8 * count)
    offsets = rng.uniform(-1, 1, size=(nearby, len(lower)))
    population[:nearby] = previous_pose + offsets * settings["start_spread"] * (upper - lower)
    population[0] = previous_pose
    # The optional candidate preserves the current answer when refining a loop endpoint.
    if existing_pose is not None:
        population[1] = existing_pose
    population = np.clip(population, lower, upper)

    # Generation 0 is the starting population. Record the best and mean fitness
    # after each generation so convergence can be plotted after the run.
    history = []
    generations = settings["generations"]
    for generation in range(generations + 1):
        fitness = pose_fitness(poses=population, target=target, previous_pose=previous_pose,
                               foot_positions=foot_positions, floor=floor,
                               continuity_weight=continuity_weight)
        best = int(np.argmax(fitness))
        history.append([fitness[best], fitness.mean()])
        if generation == generations:
            return population[best].copy(), np.asarray(history)
        population = next_population(population, fitness, best, limits, settings, rng)


def refine_cycle_join(angles, targets, foot_positions, limits, floor, settings, seed):
    """Tune the end poses while keeping track of both neighbouring frames."""
    # Frame 299 leads into frame 0 during replay. Refine those two poses twice
    # because changing one changes the neighbour seen by the other.
    local = dict(settings, generations=110, start_spread=0.005,
                 mutation_size=0.65 * settings["mutation_size"])
    last = len(angles) - 1
    for attempt, frame in enumerate((last, 0, last, 0)):
        before = angles[frame - 1]
        after = angles[0 if frame == last else frame + 1]
        other_end = before if frame == 0 else after
        # Use the mean of both neighbour poses as the reference. Raise the
        # continuity weight during this small search to favour a smoother join.
        anchor = (before + after) / 2
        current = angles[frame]
        candidate, _ = search_pose(
            targets[frame], anchor, foot_positions, limits, floor, local,
            seed + 2001 + attempt, existing_pose=current, continuity_weight=0.06,
        )
        old_score, new_score = pose_fitness(
            np.array([current, candidate]), targets[frame], anchor, foot_positions, floor, 0.06
        )
        # Compare the biggest joint changes, in radians, before and after the update.
        # Keep the new pose if the fitness holds, the worst neighbouring jump
        # gets smaller and the transition at the loop boundary also holds or improves.
        old_seam = np.max(np.abs(current - other_end))
        new_seam = np.max(np.abs(candidate - other_end))
        old_jump = max(np.max(np.abs(current - before)), np.max(np.abs(current - after)))
        new_jump = max(np.max(np.abs(candidate - before)), np.max(np.abs(candidate - after)))
        if new_score >= old_score and new_jump < old_jump and new_seam <= old_seam:
            angles[frame] = candidate


def evolve_cycle(targets, neutral, foot_positions, limits, follow, first, seed):
    # Use the height of a foot in the neutral pose as the model's floor reference.
    floor = foot_positions(np.array([neutral]))[0, 0, 2]
    # Seed the first frame with a solution for its preceding frame in the loop.
    previous_pose, history = search_pose(
        targets[-1], neutral, foot_positions, limits, floor, first, seed
    )
    # A winning chromosome becomes the reference for the next frame. Each frame
    # gets a different, repeatable seed because it solves a slightly different pose.
    poses = []
    for frame, target in enumerate(targets):
        previous_pose, _ = search_pose(
            target, previous_pose, foot_positions, limits, floor, follow, seed + frame + 1
        )
        poses.append(previous_pose)
    # Stack all 300 winning chromosomes to make the joint-angle table for the walk.
    angles = np.asarray(poses)
    seam_before = np.degrees(np.max(np.abs(angles[-1] - angles[0])))
    refine_cycle_join(angles, targets, foot_positions, limits, floor, follow, seed)
    return angles, history, float(seam_before)
