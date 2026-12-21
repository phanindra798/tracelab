# 0001 — Symbolic environment first, physics later

**Status:** accepted · 2026-12-21

## Context
We need environments where LLM agents control a robot arm, with programmatic success
checks and full traces. Physics simulators (MuJoCo, robosuite) are slower to set up and debug.

## Options
1. Start directly with a MuJoCo arm.
2. Start with a symbolic tabletop (pure Python), add physics later behind the same interface.

## Decision
Option 2. `SymbolicTabletop` (Level 0) implements the `RobotEnv` protocol. The harness only
talks to that protocol, so the Level 1 physics env can be swapped in later.

## Consequences
- The whole pipeline (tasks, harness, traces, statistics, tests) runs in seconds with no GPU.
- Level 0 can't model grasp physics or perception noise; faults are simulated instead.
- Experiment E5 must check whether Level 0 conclusions transfer to Level 1.
