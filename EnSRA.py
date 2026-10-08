"""
Enhanced Schrödinger Rat Algorithm with Adaptive Quantum-Inspired Superposition 
and Golden Ratio Perturbation (SRA-AQSB)

This implementation includes two main enhancement mechanisms:
1. AQSB: Adaptive Quantum-Inspired Superposition with Fitness-Distance Balance
2. QGRP: Quantum-Guided Golden Ratio Perturbation Operator

Author: [Your Name]
Date: [Date]
"""

import random
import numpy as np
import math
from solution import solution
import time

def EnSRA(objf, lb, ub, dim, PopSize, iters, function_name):
    """
    Enhanced Schrödinger Rat Algorithm with AQSB and QGRP mechanisms
    
    Parameters:
    -----------
    objf : object
        Objective function to optimize
    lb : float or list
        Lower bound(s) of search space
    ub : float or list
        Upper bound(s) of search space
    dim : int
        Problem dimension
    PopSize : int
        Population size
    iters : int
        Maximum number of iterations
    function_name : str
        Name of the optimization function
    
    Returns:
    --------
    solution object containing optimization results
    """
    
    # ========== INITIALIZATION PHASE ==========
    
    # Convert bounds to arrays if necessary
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim
    lb = np.array(lb)
    ub = np.array(ub)
    
    # Schrödinger equation parameters
    L = 0.5  # Box length parameter
    h = 6.625e-34  # Planck's constant
    
    # Initialize population and fitness arrays
    Cost = np.full(PopSize, float("inf"))
    pos = np.zeros((PopSize, dim))
    Psai = np.zeros((PopSize, dim))  # Wave function (Schrödinger-based)
    quantum_states = np.zeros((PopSize, dim))  # Quantum states for AQSB
    
    # Initialize population randomly within bounds
    for i in range(dim):
        pos[:, i] = np.random.uniform(0, 1, PopSize) * (ub[i] - lb[i]) + lb[i]
    
    # Initialize wave functions and evaluate fitness
    for i in range(PopSize):
        for j in range(dim):
            pos[i, j] = np.clip(pos[i, j], lb[j], ub[j])
            # Schrödinger wave function initialization
            Psai[i, j] = math.sqrt(2/L) * np.sin(pos[i, j]) * np.exp(2)
        Cost[i] = objf.evaluate(pos[i, :])
    
    # Sort population by fitness
    SmellIndex = np.argsort(Cost)
    SmellOrder = np.sort(Cost)
    Best_Cost = SmellOrder[0]
    Worst_Cost = SmellOrder[-1]
    Best_X = pos[SmellIndex[0], :].copy()
    Best_Psai = Psai[SmellIndex[0], :].copy()
    Worst_Psai = Psai[SmellIndex[-1], :].copy()
    
    # Initialize solution object and tracking
    convergence_curve = np.zeros(iters)
    s = solution()
    
    print(f'EnSRA is optimizing +"{function_name}"')
    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    
    # Elite archive for dimensional analysis
    elite_size = min(5, PopSize // 10)
    elite_archive = np.zeros((elite_size, dim))
    
    # Golden ratio constant
    phi = 0.618
    
    # ========== MAIN OPTIMIZATION LOOP ==========
    
    for l in range(iters):
        
        # Update convergence parameter (Eq. 1)
        b = 1 - (l ** 0.2) / (iters ** 0.2)
        
        # Update sorted indices and wave functions
        SmellIndex = np.argsort(Cost)
        SmellOrder = np.sort(Cost)
        Best_Psai = Psai[SmellIndex[0], :].copy()
        Worst_Psai = Psai[SmellIndex[-1], :].copy()
        
        # Calculate ranking probability for each agent (Eq. 2)
        Seq = np.arange(PopSize)
        R = PopSize - Seq
        p = (R / PopSize) ** 2
        
        # Update elite archive with best solutions
        elite_archive = pos[SmellIndex[:elite_size], :].copy()
        
        # ========== AQSB: Diversity Metrics Calculation ==========
        
        # Calculate population centroid
        mean_pos = np.mean(pos, axis=0)
        
        # Fitness diversity coefficient (Eq. 3)
        fitness_diversity = np.std(Cost) / (np.mean(Cost) + 1e-10)
        
        # Spatial diversity measure (Eq. 4)
        spatial_diversity = np.mean([np.linalg.norm(pos[i] - mean_pos) 
                                     for i in range(PopSize)])
        
        # Adaptive quantum factor (Eq. 5)
        quantum_factor = np.exp(-3 * l / iters) * (1 + fitness_diversity)
        
        # ========== INDIVIDUAL POSITION UPDATE ==========
        
        for i in range(PopSize):
            
            # Agent-specific probability
            h2 = p[i]
            
            # Random velocity component
            vc = np.random.uniform(-b, b, dim)
            
            # Levy flight for exploration
            Z = Levy(dim)
            
            # ========== AQSB: Quantum State Computation ==========
            
            # Normalized distance to best solution (Eq. 6)
            distance_to_best = np.linalg.norm(pos[i, :] - Best_X)
            normalized_distance = distance_to_best / (np.linalg.norm(ub - lb) + 1e-10)
            
            # Quantum state based on fitness-distance balance (Eq. 7)
            quantum_states[i, :] = np.tanh(
                quantum_factor * (1 - normalized_distance) * 
                (Best_Cost / (Cost[i] + 1e-10))
            )
            
            # ========== HIERARCHICAL POSITION UPDATE ==========
            
            # Level 1: Random reinitialization (3% probability)
            if random.random() < 0.03:
                Xnew = np.random.uniform(0, 1, size=dim) * (ub - lb) + lb
            
            else:
                # Select two random distinct agents
                ids_except_current = [idx for idx in range(PopSize) if idx != i]
                id_1, id_2 = random.sample(ids_except_current, 2)
                
                # Level 2: Probability-based exploration vs exploitation
                if np.abs(p[i]) >= 0.5:
                    # Exploration phase
                    if np.random.rand() < 0.5:
                        # Quantum-enhanced memory-based search (Eq. 8)
                        quantum_shift = (quantum_states[i, :] * 
                                       np.random.randn(dim) * spatial_diversity)
                        Xnew = (random.random() + 2 * pos[i, :] - 
                               pos[i-1, :] + quantum_shift)
                    else:
                        # Levy flight-based exploration (Eq. 9)
                        Xnew = (Best_X - 0.1 * Z + 
                               np.random.rand() * ((ub - lb) * np.random.rand() + lb))
                else:
                    # Exploitation phase: Wave-guided position update
                    # Position 1: Best-guided with wave interference (Eq. 10)
                    pos_1 = (Best_X + random.random() * vc * 
                            (h * (Best_Psai - Worst_Psai) + 
                             h2 * (Psai[id_1, :] - 2 * Psai[i, :] + Psai[id_2, :])) / 
                            Psai[i, :])
                    
                    # Position 2: Self-guided with wave interference (Eq. 11)
                    pos_2 = (pos[i, :] + random.random() * vc * 
                            (h * (Best_Psai - Worst_Psai) + 
                             h2 * (Psai[id_1, :] + 2 * Psai[i, :] + Psai[id_2, :])) / 
                            Psai[i, :])
                    
                    # Randomly select between pos_1 and pos_2
                    Xnew = pos_1 if np.random.rand() < 0.5 else pos_2
                
                # ========== QGRP: Golden Ratio Perturbation Operator ==========
                
                # Level 3: Apply QGRP with 20% probability
                if np.random.rand() < 0.2:
                    # Select random agents for difference vector
                    id_1, id_2 = random.sample(ids_except_current, 2)
                    
                    # Candidate 1: Local refinement around current position (Eq. 12)
                    cand_1 = pos[i, :] - phi * (pos[id_1, :] - pos[id_2, :])
                    
                    # Candidate 2: Refinement around best solution (Eq. 13)
                    cand_2 = Best_X + phi * (pos[id_1, :] - pos[id_2, :])
                    
                    # Select candidate with quantum-guided noise (Eq. 14)
                    if np.random.rand() < 0.5:
                        Xnew = cand_2 + 0.1 * np.random.randn(dim) * quantum_states[i, :]
                    else:
                        Xnew = cand_1
            
            # ========== BOUNDARY HANDLING AND EVALUATION ==========
            
            # Ensure solution is within bounds
            Xnew = np.clip(Xnew, lb, ub)
            
            # Evaluate new solution
            Xnew_Cost = objf.evaluate(Xnew)
            
            # Greedy selection: Update if new solution is better
            if Xnew_Cost < Cost[i]:
                Cost[i] = Xnew_Cost
                pos[i, :] = Xnew.copy()
                
                # Update global best if necessary
                if Cost[i] < Best_Cost:
                    Best_X = pos[i, :].copy()
                    Best_Cost = Cost[i]
            
            # Update worst cost
            if Cost[i] > Worst_Cost:
                Worst_Cost = Cost[i]
            
            # Update Schrödinger wave function (Eq. 15)
            Psai[i, :] = np.sin(random.random() * pos[i, :])
        
        # Record best fitness for this iteration
        convergence_curve[l] = Best_Cost
    
    # ========== FINALIZATION ==========
    
    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = convergence_curve
    s.optimizer = "EnSRA"
    s.objfname = function_name
    s.best = Best_Cost
    s.bestIndividual = Best_X
    
    return s


def Levy(dim):
    """
    Generate Levy flight random walk for exploration
    
    Parameters:
    -----------
    dim : int
        Dimension of the Levy flight vector
    
    Returns:
    --------
    step : numpy array
        Levy flight step vector
    """
    beta = 1.5
    
    # Calculate sigma using gamma functions
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) / 
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    
    # Generate Levy distributed random numbers
    u = 0.01 * np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    
    # Levy flight step
    step = u / np.power(np.abs(v), 1 / beta)
    
    return step