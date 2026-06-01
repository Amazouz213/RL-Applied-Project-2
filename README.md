# RLHF Project — PPO-RLHF and DPO on Classic Control

This project implements and compares two preference-based reinforcement
learning algorithms — **PPO-RLHF** and **DPO** — on two classic control
environments: **CartPole-v0** and **Acrobot-v1**.

## Repository structure

We use two parallel sets of notebooks, one per environment. The workflow
is identical for both:


## How to run

The pipeline is the same for both environments. Replace `{env}` with
`CartPole` or `Acrobot` in what follows.

### Step 1 — Train the reference policies

Open and run **`Train_References_{env}.ipynb`**.

This trains two reference policies per random seed using REINFORCE
with a hand-coded baseline (OPPO):

- **pi_1**: the strong reference, saved when the policy reaches the
  task's optimal score
- **pi_2**: the weak reference, saved when the policy reaches about
  half the optimal score

The `.pth` files are written to the `Policies/` folder, e.g.:

### Step 2 — Run the preference-based algorithm

Open either **`PPO_RLHF_{env}.ipynb`** or **`DPO_{env}.ipynb`** and
run it end-to-end.

Each notebook performs three things internally:

1. **Generates trajectories then the preference pairs** directly from the saved `pi_1` and
   `pi_2` using a Bradley-Terry oracle:
   $P(\tau_1 \succ \tau_2) = \sigma(R_1 - R_2)$.
   This step is done *inside* the PPO/DPO notebook — there is no
   separate trajectory-generation script.

2. **For PPO-RLHF**: trains a reward model on the preferences, then
   runs PPO using the learned reward (with a KL anchor to pi_1).

   **For DPO**: trains the policy directly on the preferences in a
   single supervised stage.

3. **Evaluates** the resulting policy  and produces plots.
