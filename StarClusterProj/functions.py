import matplotlib.pyplot as plt
import numpy as np

eps = 0.01
gravConst = 1

def calcForces(pos, mass):
    r = pos[:,None,:] - pos[None,:,:]
    r2 = np.sum(r**2, axis=2)

    r2_soft = r2 + eps**2
    r3 = r2_soft * np.sqrt(r2_soft)

    massProd = mass[:,None] * mass[None,:]

    f = -(gravConst * massProd[:, :, None]) * r / r3[:, :, None]
    
    return np.sum(f, axis=1)

def calcPotentialEnergy(pos, mass):
    r = pos[:, None, :] - pos[None, :, :]
    r2 = np.sum(r**2, axis=2)

    distances = np.sqrt(r2 + eps**2)

    massProd = mass[:, None] * mass[None, :]

    potentialMatrix = -gravConst * massProd / distances

    return np.sum(np.triu(potentialMatrix, k=1))

def calcKineticEnergy(vel, mass):
    vel2 = np.sum(vel**2, axis=1)
    return 0.5 * np.sum(mass * vel2)

def calcKineticEnergyHistory(vel, mass):
    vel2 = np.sum(vel**2, axis=1)
    return 0.5 * np.sum(mass[:,None] * vel2, axis=0)


def updatePosEuler(p, v, f, m, dt):
    a = f/m[:,None]
        
    v_new = v + a*dt
    p_new = p + v_new*dt

    return p_new, v_new

def updatePosLeapfrog(p, v, f, m, dt):
    a = f/m[:,None]

    #Kick 1
    v_05 = v + (dt/2)*a

    #Drift
    p_1 = p + (dt*v_05)

    #Kick 2
    a_1 = calcForces(p_1, m)/m[:,None]

    v_1 = v_05 + (dt/2)*a_1 

    return p_1, v_1

def resolveSimulationEuler(starNum, simLength, dt, mass, initPos, initVel):

    posHistory = np.zeros((starNum, 3, int(simLength / dt)))
    velHistory = np.zeros((starNum, 3, int(simLength / dt)))
    potentialEnergies = np.zeros(int(simLength / dt))

    starMass_new = mass
    starPos_new = initPos
    starVel_new = initVel

    for i in range(int(simLength / dt)):

        posHistory[:,:,i] = starPos_new
        velHistory[:,:,i] = starVel_new
        potentialEnergies[i] = calcPotentialEnergy(starPos_new, starMass_new)

        f = calcForces(starPos_new, starMass_new)
        
        starPos_new, starVel_new = updatePosEuler(starPos_new, starVel_new, f, starMass_new, dt)

    return posHistory, velHistory, potentialEnergies


def resolveSimulationLeapfrog(starNum, simLength, dt, mass, initPos, initVel,
                              saveInterval=100):

    numSteps = int(simLength / dt)
    numSnapshots = numSteps // saveInterval + 1

    posHistory = np.zeros((starNum, 3, numSnapshots))
    velHistory = np.zeros((starNum, 3, numSnapshots))

    kineticEnergies = np.zeros(numSnapshots)
    potentialEnergies = np.zeros(numSnapshots)
    times = np.zeros(numSnapshots)

    starMass = mass.copy()
    starPos = initPos.copy()
    starVel = initVel.copy()

    # Save initial conditions
    snapshot = 0
    posHistory[:, :, snapshot] = starPos
    velHistory[:, :, snapshot] = starVel

    kineticEnergies[snapshot] = calcKineticEnergy(starVel, starMass)
    potentialEnergies[snapshot] = calcPotentialEnergy(starPos, starMass)

    for i in range(1, numSteps + 1):

        f = calcForces(starPos, starMass)

        starPos, starVel = updatePosLeapfrog(
            starPos, starVel, f, starMass, dt
        )


        if i % saveInterval == 0:

            snapshot += 1

            posHistory[:, :, snapshot] = starPos
            velHistory[:, :, snapshot] = starVel

            kineticEnergies[snapshot] = calcKineticEnergy(
                starVel, starMass
            )

            potentialEnergies[snapshot] = calcPotentialEnergy(
                starPos, starMass
            )

            times[snapshot] = i * dt

    return posHistory, velHistory, potentialEnergies


def initialiseRadii(n, a):
    u = np.random.uniform(0, 1, n)
    mu = np.random.uniform(-1, 1, n)
    phi = np.random.uniform(0, 2*np.pi, n)
    r = a * u**(1/3) / np.sqrt(1 - u**(2/3))
    x = r * np.sqrt(1-mu**2) * np.cos(phi)
    y = r * np.sqrt(1-mu**2) * np.sin(phi)
    z = r * mu

    pos = np.column_stack((x,y,z))
    return pos

def initialiseVelocities(n, pos, mass, a):

    m = np.sum(mass)
    r2 = np.sum(pos**2, axis=1)

    v_esc = np.sqrt(
        2 * gravConst * m / np.sqrt(r2 + a**2)
    )

    # Monte Carlo Rejection sampling
    q = np.zeros(n)
    accepted = np.zeros(n, dtype=bool)

    f_max = (2/9) * (7/9)**(7/2)

    while not np.all(accepted):
        remaining = np.sum(~accepted)

        candidates = np.random.uniform(0, 1, remaining)

        y = np.random.uniform(0, 1, remaining)

        f = candidates**2 * (1-candidates**2)**(7/2)

        accept = y < f/f_max
        indices = np.where(~accepted)[0]

        q[indices[accept]] = candidates[accept]
        accepted[indices[accept]] = True

        pass

    v = q * v_esc

    mu = np.random.uniform(-1, 1, n)
    phi = np.random.uniform(0, 2*np.pi, n)

    v_x = v * np.sqrt(1-mu**2) * np.cos(phi)
    v_y = v * np.sqrt(1-mu**2) * np.sin(phi)
    v_z = v * mu

    return np.column_stack((v_x, v_y, v_z))

def initialiseMasses(n, m_min=0.08, m_break=0.5, m_max=10):

    alpha1 = 1.3
    alpha2 = 2.3

    A1 = 1
    A2 = m_break**(alpha2-alpha1)

    I1 = A1 * (m_break**(1-alpha1) - m_min**(1-alpha1)) / (1-alpha1)

    I2 = A2 * (m_max**(1-alpha2) - m_break**(1-alpha2)) / (1-alpha2)

    p1 = I1 / (I1 + I2)

    u = np.random.uniform(0, 1, n)
    masses = np.zeros(n)

    low = u < p1
    high = ~low

    # Sample lower-mass stars
    u1 = np.random.uniform(0, 1, np.sum(low))

    masses[low] = (
        m_min**(1-alpha1)
        + u1 * (m_break**(1-alpha1) - m_min**(1-alpha1))
    )**(1/(1-alpha1))

    # Sample higher-mass stars
    u2 = np.random.uniform(0, 1, np.sum(high))

    masses[high] = (
        m_break**(1-alpha2)
        + u2 * (m_max**(1-alpha2) - m_break**(1-alpha2))
    )**(1/(1-alpha2))

    return masses


