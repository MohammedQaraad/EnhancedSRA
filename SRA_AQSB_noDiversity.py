"""
SRA with AQSB only, WITHOUT the diversity term (ablation variant).

Purpose:
    Isolates the *diversity-coupling* contribution of AQSB by disabling the
    fitness diversity term sigma_f in the quantum factor computation. If the
    performance gain of full AQSB over this variant is significant, then the
    diversity coupling (not just the fitness-distance balance) is a real
    contributor to EnSRA's improvement.

Design:
    Identical to SRA_AQSB_only in every respect EXCEPT that the fitness
    diversity coefficient is forced to zero:

        Original (SRA_AQSB_only):
            quantum_factor = exp(-3t/T) * (1 + sigma_f)

        This variant (no diversity):
            quantum_factor = exp(-3t/T) * (1 + 0)  = exp(-3t/T)

    All other mechanisms (quantum-state distance/fitness coupling, position
    updates, wave-function updates) are preserved. QGRP remains disabled.
"""

import random
import numpy as np
import math
from solution import solution
import time


def SRA_AQSB_noDiversity(objf, lb, ub, dim, PopSize, iters, function_name):
    """
    SRA enhanced with AQSB only, WITHOUT the fitness-diversity term.

    Parameters
    ----------
    objf          : objective function object with .evaluate() method
    lb            : lower bound(s)
    ub            : upper bound(s)
    dim           : problem dimension
    PopSize       : population size
    iters         : maximum iterations
    function_name : name string for logging

    Returns
    -------
    solution object
    """

    # ── Bounds ──────────────────────────────────────────────────────────────
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim
    lb = np.array(lb)
    ub = np.array(ub)

    # ── Schrödinger parameters ───────────────────────────────────────────────
    L = 0.5
    h = 6.625e-34

    # ── Population initialisation ────────────────────────────────────────────
    Cost           = np.full(PopSize, float("inf"))
    pos            = np.zeros((PopSize, dim))
    Psai           = np.zeros((PopSize, dim))
    quantum_states = np.zeros((PopSize, dim))

    for i in range(dim):
        pos[:, i] = np.random.uniform(0, 1, PopSize) * (ub[i] - lb[i]) + lb[i]

    for i in range(PopSize):
        for j in range(dim):
            pos[i, j] = np.clip(pos[i, j], lb[j], ub[j])
            Psai[i, j] = math.sqrt(2 / L) * np.sin(pos[i, j]) * np.exp(2)
        Cost[i] = objf.evaluate(pos[i, :])

    SmellIndex = np.argsort(Cost)
    SmellOrder = np.sort(Cost)
    Best_Cost  = SmellOrder[0]
    Worst_Cost = SmellOrder[-1]
    Best_X     = pos[SmellIndex[0], :].copy()
    Best_Psai  = Psai[SmellIndex[0], :].copy()
    Worst_Psai = Psai[SmellIndex[-1], :].copy()

    convergence_curve = np.zeros(iters)
    s = solution()

    print(f'SRA+AQSB-noDiversity is optimizing "{function_name}"')
    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    # Golden ratio kept for structural consistency, but QGRP block is disabled
    phi = 0.618  # unused

    # ── Main loop ────────────────────────────────────────────────────────────
    for l in range(iters):

        b = 1 - (l ** 0.2) / (iters ** 0.2)

        SmellIndex = np.argsort(Cost)
        SmellOrder = np.sort(Cost)
        Best_Psai  = Psai[SmellIndex[0], :].copy()
        Worst_Psai = Psai[SmellIndex[-1], :].copy()

        Seq = np.arange(PopSize)
        R   = PopSize - Seq
        p   = (R / PopSize) ** 2

        # ── AQSB diversity metrics (with diversity DISABLED) ─────────────────
        mean_pos          = np.mean(pos, axis=0)
        # fitness_diversity is FORCED TO ZERO for this ablation variant
        fitness_diversity = 0.0
        spatial_diversity = np.mean([np.linalg.norm(pos[i] - mean_pos)
                                      for i in range(PopSize)])
        # quantum factor is now purely time-decaying (no diversity term)
        quantum_factor    = np.exp(-3 * l / iters) * (1 + fitness_diversity)

        for i in range(PopSize):

            h2 = p[i]
            vc = np.random.uniform(-b, b, dim)
            Z  = Levy(dim)

            # ── AQSB: quantum state (uses the reduced quantum factor) ────────
            distance_to_best    = np.linalg.norm(pos[i, :] - Best_X)
            normalized_distance = distance_to_best / (np.linalg.norm(ub - lb) + 1e-10)
            quantum_states[i, :] = np.tanh(
                quantum_factor * (1 - normalized_distance) *
                (Best_Cost / (Cost[i] + 1e-10))
            )

            # ── Position update ──────────────────────────────────────────────
            if random.random() < 0.03:
                Xnew = np.random.uniform(0, 1, size=dim) * (ub - lb) + lb
            else:
                ids_except_current = [idx for idx in range(PopSize) if idx != i]
                id_1, id_2 = random.sample(ids_except_current, 2)

                if np.abs(p[i]) >= 0.5:
                    # AQSB-enhanced exploration (with reduced quantum factor)
                    if np.random.rand() < 0.5:
                        quantum_shift = (quantum_states[i, :] *
                                         np.random.randn(dim) * spatial_diversity)
                        Xnew = (random.random() + 2 * pos[i, :] -
                                pos[i - 1, :] + quantum_shift)
                    else:
                        Xnew = (Best_X - 0.1 * Z +
                                np.random.rand() * ((ub - lb) * np.random.rand() + lb))
                else:
                    # Exploitation (identical to SRA_AQSB_only)
                    pos_1 = (Best_X + random.random() * vc *
                             (h * (Best_Psai - Worst_Psai) +
                              h2 * (Psai[id_1, :] - 2 * Psai[i, :] + Psai[id_2, :])) /
                             Psai[i, :])
                    pos_2 = (pos[i, :] + random.random() * vc *
                             (h * (Best_Psai - Worst_Psai) +
                              h2 * (Psai[id_1, :] + 2 * Psai[i, :] + Psai[id_2, :])) /
                             Psai[i, :])
                    Xnew = pos_1 if np.random.rand() < 0.5 else pos_2

                # ── QGRP is DISABLED for this ablation variant ───────────────
                # (no QGRP block here — consistent with SRA_AQSB_only.py)

            # ── Boundary & evaluation ────────────────────────────────────────
            Xnew      = np.clip(Xnew, lb, ub)
            Xnew_Cost = objf.evaluate(Xnew)

            if Xnew_Cost < Cost[i]:
                Cost[i]   = Xnew_Cost
                pos[i, :] = Xnew.copy()
                if Cost[i] < Best_Cost:
                    Best_X    = pos[i, :].copy()
                    Best_Cost = Cost[i]

            if Cost[i] > Worst_Cost:
                Worst_Cost = Cost[i]

            Psai[i, :] = np.sin(random.random() * pos[i, :])

        convergence_curve[l] = Best_Cost

    # ── Finalise ─────────────────────────────────────────────────────────────
    timerEnd = time.time()
    s.endTime        = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime  = timerEnd - timerStart
    s.convergence    = convergence_curve
    s.optimizer      = "SRA+AQSB-noDiversity"
    s.objfname       = function_name
    s.best           = Best_Cost
    s.bestIndividual = Best_X

    return s


# ── Levy flight (unchanged helper) ───────────────────────────────────────────
def Levy(dim):
    beta  = 1.5
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u    = 0.01 * np.random.randn(dim) * sigma
    v    = np.random.randn(dim)
    step = u / np.power(np.abs(v), 1 / beta)
    return step