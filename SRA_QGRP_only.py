"""
SRA with QGRP Only (No AQSB)
Ablation variant: Tests the effect of the Quantum-Guided Golden Ratio
Perturbation operator WITHOUT the Adaptive Quantum-Inspired Superposition.
"""

import random
import numpy as np
import math
from solution import solution
import time


def SRA_QGRP_only(objf, lb, ub, dim, PopSize, iters, function_name):
    """
    SRA enhanced with QGRP mechanism only (AQSB disabled).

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
    Cost  = np.full(PopSize, float("inf"))
    pos   = np.zeros((PopSize, dim))
    Psai  = np.zeros((PopSize, dim))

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

    print(f'SRA+QGRP (no AQSB) is optimizing "{function_name}"')
    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    # Golden-ratio constant for QGRP
    phi = 0.618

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

        # ── AQSB is disabled: no diversity metrics computed ───────────────────
        # A fixed small quantum_states array is used as a neutral perturbation
        # weight (zero → no quantum guidance in QGRP noise term)
        neutral_quantum = np.zeros((PopSize, dim))

        for i in range(PopSize):

            h2 = p[i]
            vc = np.random.uniform(-b, b, dim)
            Z  = Levy(dim)

            if random.random() < 0.03:
                Xnew = np.random.uniform(0, 1, size=dim) * (ub - lb) + lb
            else:
                ids_except_current = [idx for idx in range(PopSize) if idx != i]
                id_1, id_2 = random.sample(ids_except_current, 2)

                if np.abs(p[i]) >= 0.5:
                    # Original SRA exploration (no AQSB shift)
                    if np.random.rand() < 0.5:
                        Xnew = (1 * random.random() + 2 * pos[i, :] - pos[i - 1, :])
                    else:
                        Xnew = (Best_X - 0.1 * Z +
                                np.random.rand() * ((ub - lb) * np.random.rand() + lb))
                else:
                    pos_1 = (Best_X + random.random() * vc *
                             (h * (Best_Psai - Worst_Psai) +
                              h2 * (Psai[id_1, :] - 2 * Psai[i, :] + Psai[id_2, :])) /
                             Psai[i, :])
                    pos_2 = (pos[i, :] + random.random() * vc *
                             (h * (Best_Psai - Worst_Psai) +
                              h2 * (Psai[id_1, :] + 2 * Psai[i, :] + Psai[id_2, :])) /
                             Psai[i, :])
                    Xnew = pos_1 if np.random.rand() < 0.5 else pos_2

                # ── QGRP: active for this ablation variant ────────────────────
                if np.random.rand() < 0.2:
                    id_1, id_2 = random.sample(ids_except_current, 2)
                    cand_1 = pos[i, :]  - phi * (pos[id_1, :] - pos[id_2, :])
                    cand_2 = Best_X     + phi * (pos[id_1, :] - pos[id_2, :])

                    # Quantum-guided noise uses neutral (zero) states → pure QGRP
                    if np.random.rand() < 0.5:
                        Xnew = cand_2 + 0.1 * np.random.randn(dim) * neutral_quantum[i, :]
                    else:
                        Xnew = cand_1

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
    s.optimizer      = "SRA+QGRP"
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
