# Proposed APFM mathematical core

The equations below are proposed computational laws for this project. They are not established laws of physics.

## 1. Possibility-field policy

For action `a`, state `s_t`, intention `g_t`, and learned data `D_t`:

`pi_t(a) = sum_k lambda_(k,t) pi_k(a | s_t, g_t, D_t)`

The experts are goal alignment, empowerment, information, effort, and safety. The non-negative weights sum to one.

## 2. Adaptive free-weight law

`lambda_t = softmax(u_t)`

`u_(k,t+1) = (1-rho)u_(k,t) + eta A_t [pi_k(a_t)/pi_t(a_t) - mean_j pi_j(a_t)/pi_t(a_t)] + z_(k,t)`

Here `A_t = r_t - rbar_t` is an outcome advantage and `z_(k,t)` contains metacognitive signals such as prediction surprise and low energy. This lets the objective itself adapt rather than only adapting the action values.

## 3. Learned world transition

`shat_(t+1) = F_theta(s_t, a_t)`

`theta_(t+1) = theta_t + alpha [s_(t+1)-shat_(t+1)] [s_t;1]^T / [1 + c ||[s_t;1]||^2]`

The current prototype uses an action-conditioned online linear world model. It can be replaced by a neural world model without changing the policy equations.

## 4. Observation compression

`C_t = log(|A|) - H(pi_t)`

This measures how strongly the agent has compressed many possible actions into a narrower present decision.

## 5. Empowerment / future control

The formal target is:

`E_h(s_t) = max_p(a_(t:t+h-1)) I(A_(t:t+h-1); S_(t+h) | S_t=s_t)`

The prototype uses a computationally cheap dispersion proxy over predicted action-conditioned future states.

## 6. Creation index

`K_t = Delta G_t + beta Delta E_t + gamma IG_t - mu W_t - nu Risk_t`

Creation is defined as increased goal realization and controllable future possibility, after subtracting work and risk. It is reconfiguration of existing state and energy, not matter from nothing.

## 7. Compression-expansion duality

`present selection: C_t >= 0`

`future expansion: X_t = E(s_(t+1)) - E(s_t)`

The hypothesis is that intelligent creation alternates between compressing current uncertainty enough to act and expanding future controllability through the consequences of that action.
