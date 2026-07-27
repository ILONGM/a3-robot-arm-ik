# 2-DOF Planar Arm — Inverse Kinematics

![demo](demo.gif)

Forward kinematics answers *"given these joint angles, where is the tip?"*.
Inverse kinematics asks the question *"I want the tip here —
what angles get me there?"* Move the mouse and the arm reaches for the cursor in
real time. Two solvers are implemented and can be switched live (`s`)

## Two solvers

**Analytic (`ik_analytic`)** — closed form for the 2-link case, from the triangle
formed by base, elbow and target:
Exact and instant — but derived by hand for this specific arm, and it does not
generalize beyond two links.

**Numerical (`ik_jacobian`)** — iterative, works for any number of links:

- The Jacobian is measured, not derived: nudge each joint by ±ε, observe how far
  the tip moves, divide by 2ε (central finite differences). Column *j* is the
  tip velocity produced by joint *j*.
- Each step: `error = target − tip`, then `Δangles = pinv(J) @ error`, applied at
  a fraction (gain) because the Jacobian is only valid locally — structurally the
  same loop as gradient descent, gain playing the role of learning rate.
- The pseudo-inverse handles both redundancy (more joints than task dimensions:
  it picks the minimum-norm solution) and rank deficiency at singularities.
- Warm start: the demo seeds each solve with the current configuration, so it
  converges in a few iterations and the arm moves continuously instead of
  jumping between solutions.

## Singularities, made visible

With the arm fully extended, the Jacobian's first row is exactly zero: no joint
motion can move the tip radially at first order — the tip sits at a maximum of
reach, and a maximum is flat. The two columns become parallel, the matrix drops
rank, and the pseudo-inverse starts demanding huge joint changes. This is why
the numerical solver gets jittery near the outer boundary while the analytic one
stays crisp, and why industrial controllers actively avoid extended poses.
Targets outside the reachable annulus are projected onto its nearest boundary
and flagged in red, rather than failing.


## Code structure

- `ik.py` — `ik_analytic`, `jacobian_numerique`, `ik_jacobian`.
- `arm.py`, `transforms2d.py` — vendored from A2 and A1.
- `demo.py` — mouse-following demo; `s` switches solver, `e` flips the elbow.
- `test_ik.py` — pytest suite.

## Run it

```bash
pip3 install numpy matplotlib pytest
python3 demo.py    # move the mouse; 's' = solver, 'e' = elbow
pytest             # tests
```
