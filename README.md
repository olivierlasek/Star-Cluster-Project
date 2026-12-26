# N-Body Star Cluster Simulation

This is a project I've been working on to simulate star clusters you see in space. I've combined mathematical models and used numerical techniques to model long-term simulations of star clusters and I will try to investigate how well these models hold up to actually simulating real-life star clusters. 

## Physical + Mathematical model

This is the part I like! In the code I've modelled the stars and their positions/velocities/etc. as numpy arrays (for optimisation reasons of course) but for now we'll focus on each star's individual position as a vector. 

### Newtonian Gravity

We have a system of $N$ stars interacting gravitationally in three-dimensional space.

Each star $i$ has:
- Position vector $\mathbf r_i\in\mathbb R^3$.
- Velocity vector $\mathbf v_i\in\mathbb R^3$.
- Mass $m_i$.

From Newton's 2nd and 3rd laws, we know that every star $i$ exerts an equal and opposite force on every other star:

$$ 
m_i\frac{d^2\mathbf r_i}{dt^2}=\mathbf F_i
$$

Which by Newton's law of universal gravitation: 

$$
\mathbf F_i =
-G\sum_{\substack{j=1\\j\neq i}}^N
\frac{m_im_j(\mathbf r_i-\mathbf r_j)}
{|\mathbf r_i-\mathbf r_j|^3}
$$

This is known in the business as the N-Body problem and it has no analytical solution for $N \ge 3$ which means we need to simulate it using numerical approaches. 

### Gravitational Softening

The issue of this equation is if $|\mathbf r_i - \mathbf r_j| \to 0$ (i.e. the distance between the two stars gets really really close) then our gravitational force $\mathbf F_i$ becomes unbounded which leads to numerical singularities which is a problem if we want to simulate actual stars. 

In order to fix this problem, we add a gravitational softening parameter $\epsilon$, which prevents the denominator from ever approaching zero.

$$
r_{\text{soft}}=\sqrt{r^2+\varepsilon^2}
$$

So, our force equation becomes: 

$$
\mathbf F_i =
-G\sum_{j\neq i}
\frac{m_im_j(\mathbf r_i-\mathbf r_j)}
{(|\mathbf r_i-\mathbf r_j|^2+\varepsilon^2)^{3/2}}
$$

And, consequently, our potential equation becomes: 

$$
U=-G\sum_{i<j}
\frac{m_im_j}
{\sqrt{|\mathbf r_i-\mathbf r_j|^2+\varepsilon^2}}
$$

Here, we sum over $i<j$ in order to prevent counting the same interaction twice. 

In our simulation, we will use $\epsilon = 0.01$ and $G = 1$. 

### Numerical Integration Methods

Before we stated that there is no analytical solution to the N-body problem and I wasn't lying! In this case, we need to use Numerical Methods to try solve this problem. Of course, in this case, our solution isn't exact but it should be sufficiently close! 

We could use **symplectic Euler**, and as much as I love Euler, this one isn't going to cut it for large $N$. We need to use something that preserves the total energy as well as possible. We will use **leapfrog** integration.

This method works in three parts: 

#### First Kick: Update the velocity by a half-step

$$
\mathbf v_{n+\frac12}
=
\mathbf v_n+\frac{\Delta t}{2}\mathbf a_n
$$

#### Drift: Update the position using the half-step velocity

$$
\mathbf r_{n+1}
=
\mathbf r_n+\Delta t\mathbf v_{n+\frac12}
$$

#### Second Kick: Calculate the new acceleration and complete the velocity update

$$
\mathbf v_{n+1}
=
\mathbf v_{n+\frac12}
+\frac{\Delta t}{2}\mathbf a_{n+1}
$$

This method has the useful property of being **symplectic**, meaning it preserves the underlying Hamiltonian structure of the system (a fancy way of saying total energy in this case).

This is useful as we ideally want energy to be conserved over long time periods. 

### The Plummer Model: Initialising Positions

This is where things get interesting. Of course star clusters don't have random position distributions and we shouldn't just start with them having a random starting distribution! The Plummer Model models starting positions for star cluster and our job is to see how these star positions will evolve with time. 

The density profile is: 

$$
\rho(r)=
\frac{3M}{4\pi a^3}
\left(1+\frac{r^2}{a^2}\right)^{-5/2}
$$

where:
- $M$ is the total mass of the cluster.
- $a$ is the Plummer scale radius.
- $r$ is the radial distance from the centre. 

Since this models a sphere (called a Plummer Sphere), we can multiply both sides by the volume of this sphere which is $\frac{4\pi a^3}{3}$ and get the mass distribution $M(r)$: 

$$
M(r)=M\frac{r^3}{(r^2+a^2)^{3/2}}
$$

And dividing both sides by the mass $M$ normalises the distribution and importantly gives us a cumulative probability distribution: 

$$
P(R\leq r)=
\frac{r^3}{(r^2+a^2)^{3/2}}
$$

Now remember what we're looking for. We want to generate our positions with respect to the Plummer Model, so, we want to solve for $r$. We will use **Inverse Transform Sampling**: 

Let $u\sim U(0,1)$. Setting the cumulative distribution equal to $u$:

$$
u=\frac{r^3}{(r^2+a^2)^{3/2}}
$$

Rearranging gives: 

$$
r=\frac{au^{1/3}}{\sqrt{1-u^{2/3}}}
$$

Since we're working in spherical coordinates, we now generate random angles. There is no need to think too hard about this as our Plummer model is isotropic because everything is symmetrical. So: 
$$
\mu=\cos\theta\sim U(-1,1)
$$
$$
\phi\sim U(0,2\pi)
$$

It's a bit weird that $\cos\theta\sim U(-1,1)$ and not $\theta\sim U(0,\pi)$, but there's a good reason for this. 

Each area element is: 

$$
dA=r^2\sin\theta\,d\theta\,d\phi
$$

So, to make the probability of selecting a point proportional to the area, we sample $\cos\theta$, not just $\theta$.

Now we simply just convert everything to Cartesian coordinates: 

$$
x=r\sqrt{1-\mu^2}\cos\phi
$$
$$
y=r\sqrt{1-\mu^2}\sin\phi
$$
$$
z=r\mu
$$

This produces our spherically symmetric distribution of stars following the Plummer density profile! 

### The Plummer Model: Initialising Velocities

We've only covered half of the problem. You see, in order for things to remain gravitationally bound - for example: a satellite orbiting earth - things need to move! And this case is no different. 

For the Plummer model, the gravitational potential is: 

$$
\Phi(r)=-\frac{GM}{\sqrt{r^2+a^2}}
$$

The escape velocity at radius $r$ is therefore: 
$$
v_{\mathrm{esc}}(r)=
\sqrt{\frac{2GM}{\sqrt{r^2+a^2}}}
$$

Now we use a dimensionless velocity variable:
$$
q=\frac{v}{v_{\mathrm{esc}}}
$$

This is akin to normalising since we want $v<v_{esc}$. 

For an isotropic Plummer model, the probability density of $q$ is proportional to: 
$$
\boxed{
f(q)\propto q^2(1-q^2)^{7/2},
\qquad 0\leq q\leq1
}
$$

We generate samples from this distribution using **Monte Carlo rejection sampling**.

The procedure is:
1. Generate a candidate $q$ uniformly between 0 and 1.
2. Generate a random number $y$ uniformly between 0 and 1.
3. Accept the candidate if
$$
y<\frac{f(q)}{f_{\max}}
$$

where, 
$$
f_{\max}=
\frac{2}{9}\left(\frac79\right)^{7/2}
$$

4. Repeat until all velocities have been generated.

Once you have sampled $q$, we calculate the speed:
$$
v=qv_{\mathrm{esc}}
$$

Of course, we need direction too but this is no issue since, again, our Plummer model is isotropic so we follow a similar procedure as we did with initialising positions. 

### Initial Mass Function (IMF)

We've initialised the positions and velocities, so, mass is the final piece of the puzzle. 

Rather than assigning every star a mass from a uniform distribution, we use a broken power-law initial mass function (IMF).

The IMF is defined using two power-law regions:

$$
\xi(m) \propto
\begin{cases}
m^{-1.3}, & 0.08 \leq m < 0.5 \\
m^{-2.3}, & 0.5 \leq m \leq 10
\end{cases}
$$

This is based on the low- and high-mass slopes of the **Kroupa initial mass function**.

The normalisation constants are chosen to ensure continuity at the break mass:

$$
A_1m_{\mathrm{break}}^{-1.3}
=
A_2m_{\mathrm{break}}^{-2.3}
$$

Rearranging gives:

$$
A_2=A_1m_{\mathrm{break}}^{2.3-1.3}
$$

The probability of sampling from each region is calculated by integrating the corresponding power laws.

For a general power law,

$$
\xi(m)=Am^{-\alpha}
$$

its integral between two mass limits is:

$$
\int_{m_1}^{m_2}Am^{-\alpha}\,dm
=
A\frac{m_2^{1-\alpha}-m_1^{1-\alpha}}{1-\alpha}
$$

These integrals are used to determine the probability of selecting each mass range.

Individual stellar masses are then generated using inverse transform sampling, sampling separately from each power-law region according to its calculated probability.

This produces a population containing many low-mass stars and progressively fewer high-mass stars. 

## Simulation Results

Here I ran a simulation with these paramaters: 

- $N=500$
- $\Delta t = 0.001$
- $(\text{Time-Steps})\Delta t = 500$ (i.e. the simulation length)
- `np.random.seed(7)`

Keep in mind for the diagrams, in order to save storage, I've recorded each paramater every 100 time-steps. 

Let's see the results! 

### Figure of Star Trajectories

![Figure of star trajectories](fig1.png)

Here we can see that lots of the stars have flung out into space. 

This may not look very good, and, to be honest it could be better but it's not all bad. These are very likely just stars with small masses. Since the figure below shows that most of the density remains confined to a small radius. 

### Figure of Star Cluster Density Evolution

![Figure of star cluster density evolution](fig6.png)

Another way of seeing if our simulation is behaving properly is looking at the Virial Ratio at each step: 

$$
\text{Virial Ratio} = \frac{2K}{|U|}
$$

This Ratio should be approximately 1. 

### Figure of Virial Ratio Evolution 

![Figure of virial ratio evolution](fig5.png)

So initially it's off to a good start but then it starts dipping below 1 as the time-steps increase. 

### Figure of Average Speed against Average Radial Distance relative to COM

![Figure of average speed against average radial distance](fig3.png)

This makes sense. An inverse relationship is expected since as the radial distance increases, the average speed should decrease. The spike at around $r=20$ is something interesting. 

Now lets look at how well our simulation is conserving its energy: 

### Figure of Energy against time

![Figure of energy against time](fig2.png)

Things clearly make sense. When kinetic energy decreases, the speed obviously decreases which means that the radius from the COM must increase to compensate so Kinetic energy and Potential Energy have negative feedback shown here. 

Let's see how well energy is conserved with this statistic: 

$$
\text{Energy Error} = \frac{|E(t) - E(0)|}{|E(0)|}
$$

### Figure of Energy error against time 

![Figure of energy error against time](fig4.png)

Okay! So leapfrog integration is working well here. Energy seems to be very well conserved and doesn't exceed an error of 0.5%! 
