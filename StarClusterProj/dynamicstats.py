import functions
import numpy as np

def compareEnergies(starNum):
    
    starPos = functions.initialiseRadii(starNum, 1)
    starMass = np.random.uniform(0, 1, size=(starNum,))
    starVel = functions.initialiseVelocities(starNum, starPos, starMass, 1)

    posHistory1, velHistory1, potentialEnergies1 = functions.resolveSimulationEuler(starNum, 10, 0.001, starMass, starPos, starVel)
    posHistory2, velHistory2, potentialEnergies2 = functions.resolveSimulationLeapfrog(starNum, 10, 0.001, starMass, starPos, starVel)

    vel2_1 = np.sum(velHistory1**2, axis=1)
    kineticEnergies1 = 0.5 * np.sum(starMass[:,None] * vel2_1, axis=0)

    vel2_2 = np.sum(velHistory2**2, axis=1)
    kineticEnergies2 = 0.5 * np.sum(starMass[:,None] * vel2_2, axis=0)

    return potentialEnergies1, kineticEnergies1, potentialEnergies2, kineticEnergies2

def centre_of_mass_vel(mass, velocities):
    return np.sum(mass[:,None] * velocities, axis=0) / np.sum(mass)

def average_vels(velocities):
    speeds = np.linalg.norm(velocities, axis=1)
    return np.mean(speeds, axis=0)


def average_rads(positions, mass):
    com = np.sum(
        positions * mass[:, None, None], axis=0
    ) / np.sum(mass)

    centred = positions - com[None, :, :]

    radii = np.linalg.norm(centred, axis=1)
    return np.mean(radii, axis=0)

def virial_ratio(pos, vel, mass, i):
    pos_i = pos[:, :, i]
    vel_i = vel[:, :, i]

    K = 0.5 * np.sum(mass * np.sum(vel_i**2, axis=1))
    U = functions.calcPotentialEnergy(pos_i, mass)

    return 2*K / abs(U)


def radialDensityEvolution(pos, mass, dt=0.001,
                           numBins=12, numSnapshots=100):

    timeIndices = np.linspace(
        0, pos.shape[2] - 1,
        numSnapshots, dtype=int
    )

    # Find the maximum radius across all selected snapshots
    maxRadius = 0

    for i in timeIndices:
        pos_i = pos[:, :, i]
        com = np.average(pos_i, axis=0, weights=mass)
        radii = np.linalg.norm(pos_i - com, axis=1)
        maxRadius = max(maxRadius, np.max(radii))

    # Fixed radial bins
    binEdges = np.linspace(0, maxRadius * 1.001, numBins + 1)
    binCentres = (binEdges[:-1] + binEdges[1:]) / 2

    shellVolumes = (4/3) * np.pi * (
        binEdges[1:]**3 - binEdges[:-1]**3
    )

    densityHistory = []

    for i in timeIndices:
        pos_i = pos[:, :, i]

        # Centre of mass
        com = np.average(pos_i, axis=0, weights=mass)

        # Distances relative to centre of mass
        radii = np.linalg.norm(pos_i - com, axis=1)

        # Mass inside each spherical shell
        shellMass, _ = np.histogram(
            radii, bins=binEdges, weights=mass
        )

        density = shellMass / shellVolumes
        densityHistory.append(density)

    densityHistory = np.array(densityHistory)
    times = timeIndices * dt

    return times, binCentres, densityHistory



    

