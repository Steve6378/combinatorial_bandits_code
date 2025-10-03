#!/usr/bin/env python3
"""
Combinatorial Bandit Implementation with Beta Distribution
Using concentration parameter = 10 for tunable variance
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Set, Dict, Optional
from collections import deque, defaultdict, Counter
import itertools
from dataclasses import dataclass
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for experiments"""
    M: int  # Number of players
    K: int  # Arms per player (1 for 0-1 problem)
    T: int  # Time horizon
    subset_pct: float  # Percentage of feasible combinations
    seed: int = 42


class CombinatorialBanditEnv:
    """
    Environment for combinatorial bandits
    Supports both 0-1 problem (K=1) and multi-arm problem (K>1)
    
    Uses Beta distribution for naturally bounded rewards in [0,1]
    Concentration parameter controls variance while preserving mean
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.M = config.M
        self.K = config.K
        self.T = config.T
        self.rng = np.random.default_rng(config.seed)
        
        # CONCENTRATION PARAMETER - controls variance
        # Higher value = lower variance (more peaked distribution)
        self.concentration = 10  # As requested
        
        # Generate feasible set F
        self.F = self._generate_feasible_set(config.subset_pct)
        
        # Generate true mean rewards for each arm
        # Shape: (M, K) - each player has K arms
        # These are the TRUE means of the Beta distributions
        self.mu = self.rng.uniform(0.2, 0.8, size=(self.M, self.K))
        
        # Find optimal combinatorial arm
        # No need to compute "clipped means" - Beta mean IS the true mean!
        self.mu_star, self.a_star = self._find_optimal_arm()
        
        logger.info(f"Environment initialized: M={self.M}, K={self.K}, |F|={len(self.F)}")
        logger.info(f"Beta concentration parameter: {self.concentration}")
        logger.info(f"Optimal reward: {self.mu_star:.4f}")
        logger.info(f"Optimal arm: {self.a_star}")
    
    def _generate_feasible_set(self, subset_pct: float) -> List[Tuple]:
        """Generate random subset of all possible joint actions"""
        if self.K == 1:
            # 0-1 problem: each element is 0 (don't pull) or 1 (pull)
            all_combinations = list(itertools.product([0, 1], repeat=self.M))
        else:
            # Multi-arm: each element is 0 (don't pull) or 1...K (which arm)
            all_combinations = list(itertools.product(range(self.K + 1), repeat=self.M))
        
        # Remove the all-zeros combination (nobody pulls)
        all_combinations = [a for a in all_combinations if any(x > 0 for x in a)]
        
        # Sample subset
        subset_size = max(1, int(len(all_combinations) * subset_pct))
        feasible = self.rng.choice(len(all_combinations), size=subset_size, replace=False)
        return [all_combinations[i] for i in feasible]
    
    def _find_optimal_arm(self) -> Tuple[float, Tuple]:
        """Find the optimal combinatorial arm and its expected reward"""
        best_reward = -np.inf
        best_arm = None
        
        for arm in self.F:
            reward = self.get_expected_reward(arm)
            if reward > best_reward:
                best_reward = reward
                best_arm = arm
        
        return best_reward, best_arm
    
    def get_expected_reward(self, arm: Tuple) -> float:
        """Get expected reward for a combinatorial arm"""
        if arm not in self.F:
            return 0.0
        
        total = 0.0
        for player, action in enumerate(arm):
            if action > 0:  # Player pulls an arm
                if self.K == 1:
                    total += self.mu[player, 0]
                else:
                    total += self.mu[player, action - 1]  # action-1 because 0 means no pull
        return total
    
    def _sample_beta_reward(self, mean: float) -> float:
        """
        Sample from Beta distribution with specified mean and concentration.
        
        Beta(α, β) where:
        - α = mean * concentration
        - β = (1 - mean) * concentration
        - E[X] = mean (exactly!)
        - Var[X] = mean*(1-mean)/(concentration+1)
        
        Naturally bounded in [0,1] and 1/2-subGaussian by Hoeffding's lemma.
        """
        alpha = mean * self.concentration
        beta = (1 - mean) * self.concentration
        return self.rng.beta(alpha, beta)
    
    def pull(self, arm: Tuple, asymmetry_type: str = 'A') -> Dict:
        """
        Pull a combinatorial arm and get rewards.
        Each individual arm gives a Beta-distributed reward in [0,1].
        
        Args:
            arm: Combinatorial arm to pull
            asymmetry_type: 'A' (action), 'B' (reward), or 'C' (both)
            
        Returns:
            Dictionary with reward information based on asymmetry type
        """
        if arm not in self.F:
            return {'valid': False, 'rewards': np.zeros(self.M)}
        
        if asymmetry_type == 'A':
            # Problem A: Same reward for all players
            total_reward = 0.0
            individual_rewards = {}
            
            for player, action in enumerate(arm):
                if action > 0:
                    if self.K == 1:
                        mean = self.mu[player, 0]
                        arm_idx = 0
                    else:
                        mean = self.mu[player, action - 1]
                        arm_idx = action - 1
                    
                    # Sample from Beta distribution
                    reward = self._sample_beta_reward(mean)
                    individual_rewards[(player, arm_idx)] = reward
                    total_reward += reward
            
            return {
                'valid': True,
                'total_reward': total_reward,
                'player_rewards': np.full(self.M, total_reward),
                'individual_rewards': individual_rewards  # CRITICAL for UCB updates
            }
        
        elif asymmetry_type == 'B' or asymmetry_type == 'C':
            # Problems B/C: Independent rewards per player
            player_rewards = np.zeros(self.M)
            
            for observer in range(self.M):
                total_for_observer = 0.0
                for player, action in enumerate(arm):
                    if action > 0:
                        if self.K == 1:
                            mean = self.mu[player, 0]
                        else:
                            mean = self.mu[player, action - 1]
                        
                        # Each observer gets an independent Beta sample
                        reward = self._sample_beta_reward(mean)
                        total_for_observer += reward
                        
                player_rewards[observer] = total_for_observer
            
            return {
                'valid': True,
                'total_reward': np.mean(player_rewards),
                'player_rewards': player_rewards
            }


class mCombinatorialUCB_A:
    """
    Algorithm for Problem A: Action Asymmetry
    
    Key features:
    1. Proper individual arm updates using decomposed rewards
    2. Correct confidence interval computation
    3. Elimination of provably suboptimal arms
    """
    
    def __init__(self, env: CombinatorialBanditEnv):
        self.env = env
        self.M = env.M
        self.K = env.K
        self.T = env.T
        self.F = set(env.F)
        
        # Initialize statistics for individual arms
        if self.K == 1:
            self.n = np.zeros(self.M)  # Pull counts
            self.mu_hat = np.zeros(self.M)  # Empirical means
            self.sum_rewards = np.zeros(self.M)  # Sum of rewards (for verification)
        else:
            self.n = np.zeros((self.M, self.K))
            self.mu_hat = np.zeros((self.M, self.K))
            self.sum_rewards = np.zeros((self.M, self.K))
        
        # Create ordered sets S_m
        self.S = []
        for m in range(self.M):
            if self.K == 1:
                S_m = [a for a in env.F if a[m] == 1]
            else:
                S_m = [a for a in env.F if a[m] > 0]
            self.S.append(deque(S_m))
        
        self.current_set = 0
        self.alive = set(env.F)
        
        # Tracking
        self.regret = []
        self.cumulative_regret = 0
        self.arm_pull_counts = defaultdict(int)
        self.elimination_history = []
    
    def _get_confidence_radius(self, n: int) -> float:
        """Get confidence radius for n pulls"""
        if n == 0:
            return float('inf')
        return np.sqrt(4 * np.log(self.T) / n)
    
    def _get_ucb_lcb_individual(self, player: int, arm_idx: Optional[int] = None):
        """Get UCB/LCB for individual arm"""
        if self.K == 1:
            n = self.n[player]
            mu = self.mu_hat[player]
        else:
            n = self.n[player, arm_idx]
            mu = self.mu_hat[player, arm_idx]
        
        if n == 0:
            return float('inf'), float('-inf')
        
        epsilon = self._get_confidence_radius(n)
        ucb = mu + epsilon
        lcb = mu - epsilon
        
        return ucb, lcb
    
    def _get_ucb_lcb_combo(self, arm: Tuple) -> Tuple[float, float]:
        """Get UCB/LCB for combinatorial arm by summing individual bounds"""
        ucb_total = 0.0
        lcb_total = 0.0
        
        for player, action in enumerate(arm):
            if action > 0:
                if self.K == 1:
                    ucb, lcb = self._get_ucb_lcb_individual(player)
                else:
                    ucb, lcb = self._get_ucb_lcb_individual(player, action - 1)
                ucb_total += ucb
                lcb_total += lcb
        
        return ucb_total, lcb_total
    
    def _eliminate_suboptimal(self, t: int):
        """Eliminate arms that are provably suboptimal"""
        if len(self.alive) <= 1:
            return
        
        to_remove = []
        for arm in list(self.alive):
            ucb_arm, lcb_arm = self._get_ucb_lcb_combo(arm)
            
            # Check if this arm is dominated by any other
            for other_arm in self.alive:
                if other_arm != arm:
                    ucb_other, lcb_other = self._get_ucb_lcb_combo(other_arm)
                    if ucb_arm < lcb_other:
                        to_remove.append((arm, ucb_arm, lcb_other))
                        break
        
        # Remove eliminated arms
        for arm, ucb, lcb in to_remove:
            if arm in self.alive:
                self.alive.remove(arm)
                
                # Remove from queues
                for S_m in self.S:
                    try:
                        S_m.remove(arm)
                    except ValueError:
                        pass
                
                # Log elimination
                true_mu = self.env.get_expected_reward(arm)
                self.elimination_history.append({
                    'round': t,
                    'arm': arm,
                    'ucb': ucb,
                    'lcb': lcb,
                    'true_mu': true_mu,
                    'was_optimal': arm == self.env.a_star
                })
                
                logger.debug(f"Round {t}: Eliminated arm {arm} (UCB={ucb:.4f} < LCB={lcb:.4f})")
    
    def _update_statistics(self, arm: Tuple, result: Dict):
        """
        Update empirical means and counts.
        Uses individual arm rewards, not total reward!
        """
        individual_rewards = result['individual_rewards']
        
        for (player, arm_idx), reward in individual_rewards.items():
            if self.K == 1:
                self.n[player] += 1
                self.sum_rewards[player] += reward
                # Incremental mean update
                self.mu_hat[player] += (reward - self.mu_hat[player]) / self.n[player]
            else:
                self.n[player, arm_idx] += 1
                self.sum_rewards[player, arm_idx] += reward
                old_mean = self.mu_hat[player, arm_idx]
                self.mu_hat[player, arm_idx] += (reward - old_mean) / self.n[player, arm_idx]
    
    def run(self):
        """Run the algorithm for T rounds"""
        logger.info("\n" + "="*60)
        logger.info("STARTING PROBLEM A (ACTION ASYMMETRY) - BETA DISTRIBUTION")
        logger.info("="*60)
        
        for t in range(1, self.T + 1):
            # Eliminate suboptimal arms
            self._eliminate_suboptimal(t)
            
            # Find next arm to pull
            found_arm = False
            attempts = 0
            while not found_arm and attempts < self.M * 2:
                S_m = self.S[self.current_set]
                self.current_set = (self.current_set + 1) % self.M
                attempts += 1
                
                # Clean the queue
                while S_m and S_m[0] not in self.alive:
                    S_m.popleft()
                
                if S_m:
                    arm = S_m.popleft()
                    S_m.append(arm)  # Rotate to back
                    found_arm = True
                    break
            
            if not found_arm:
                if not self.alive:
                    logger.warning(f"No arms left at round {t}!")
                    break
                # Pick any alive arm
                arm = next(iter(self.alive))
            
            # Pull arm and observe reward
            result = self.env.pull(arm, asymmetry_type='A')
            
            # Update statistics
            self._update_statistics(arm, result)
            self.arm_pull_counts[arm] += 1
            
            # Track regret
            instant_regret = self.env.mu_star - self.env.get_expected_reward(arm)
            self.regret.append(instant_regret)
            self.cumulative_regret += instant_regret
            
            # Periodic logging
            if t % 5000 == 0:
                logger.info(f"Round {t}: Cumulative regret = {self.cumulative_regret:.2f}, "
                          f"Alive arms = {len(self.alive)}")
        
        return self.regret


class mCombinatorialUCB_B:
    """
    Algorithm for Problem B: Reward Asymmetry with Sabotage Coordination
    Players observe actions but receive independent rewards
    """
    
    def __init__(self, env: CombinatorialBanditEnv):
        self.env = env
        self.M = env.M
        self.K = env.K
        self.T = env.T
        self.F = set(env.F)
        
        # Each player maintains their own statistics
        if self.K == 1:
            self.n = [np.zeros(self.M) for _ in range(self.M)]
            self.mu_hat = [np.zeros(self.M) for _ in range(self.M)]
        else:
            self.n = [np.zeros((self.M, self.K)) for _ in range(self.M)]
            self.mu_hat = [np.zeros((self.M, self.K)) for _ in range(self.M)]
        
        # Create ordered sets S_m
        self.S = []
        for m in range(self.M):
            if self.K == 1:
                S_m = [a for a in env.F if a[m] == 1]
            else:
                S_m = [a for a in env.F if a[m] > 0]
            self.S.append(deque(S_m))
        
        self.current_set = 0
        self.alive = set(env.F)
        self.regret = []
        self.cumulative_regret = 0
        self.sabotages = 0
    
    def _get_confidence_radius(self, n: int) -> float:
        """Get confidence radius for n pulls"""
        if n == 0:
            return float('inf')
        return np.sqrt(4 * np.log(self.T) / n)
    
    def _get_ucb_lcb_combo(self, arm: Tuple, player: int) -> Tuple[float, float]:
        """Get UCB/LCB for combinatorial arm from player's perspective"""
        ucb_total = 0.0
        lcb_total = 0.0
        
        for p, action in enumerate(arm):
            if action > 0:
                if self.K == 1:
                    n = self.n[player][p]
                    mu = self.mu_hat[player][p]
                else:
                    n = self.n[player][p, action-1]
                    mu = self.mu_hat[player][p, action-1]
                
                if n == 0:
                    ucb_total += float('inf')
                    lcb_total += float('-inf')
                else:
                    epsilon = self._get_confidence_radius(n)
                    ucb_total += mu + epsilon
                    lcb_total += mu - epsilon
        
        return ucb_total, lcb_total
    
    def _check_sabotage(self, arm: Tuple) -> bool:
        """Check if any player wants to sabotage this arm"""
        for player in range(self.M):
            ucb_arm, _ = self._get_ucb_lcb_combo(arm, player)
            
            # Check if player thinks this arm is suboptimal
            for other_arm in self.alive:
                if other_arm != arm:
                    _, lcb_other = self._get_ucb_lcb_combo(other_arm, player)
                    if ucb_arm < lcb_other:
                        # Player sabotages
                        self.sabotages += 1
                        return True
        return False
    
    def _update_statistics(self, arm: Tuple, result: Dict):
        """Each player updates their own statistics"""
        player_rewards = result['player_rewards']
        
        for player in range(self.M):
            # Update statistics for arms that were pulled
            for p, action in enumerate(arm):
                if action > 0:
                    if self.K == 1:
                        # Assume equal contribution from each pulled arm
                        n_pulled = sum(1 for a in arm if a > 0)
                        attributed_reward = player_rewards[player] / n_pulled
                        
                        self.n[player][p] += 1
                        old_mean = self.mu_hat[player][p]
                        self.mu_hat[player][p] += (attributed_reward - old_mean) / self.n[player][p]
                    else:
                        n_pulled = sum(1 for a in arm if a > 0)
                        attributed_reward = player_rewards[player] / n_pulled
                        
                        self.n[player][p, action-1] += 1
                        old_mean = self.mu_hat[player][p, action-1]
                        self.mu_hat[player][p, action-1] += (attributed_reward - old_mean) / self.n[player][p, action-1]
    
    def run(self):
        """Run the algorithm for T rounds"""
        logger.info("\n" + "="*60)
        logger.info("STARTING PROBLEM B (REWARD ASYMMETRY WITH SABOTAGE)")
        logger.info("="*60)
        
        for t in range(1, self.T + 1):
            # Find next arm to pull
            found_arm = False
            attempts = 0
            
            while not found_arm and attempts < self.M * 2:
                S_m = self.S[self.current_set]
                self.current_set = (self.current_set + 1) % self.M
                attempts += 1
                
                # Clean the queue
                while S_m and S_m[0] not in self.alive:
                    S_m.popleft()
                
                if S_m:
                    arm = S_m[0]  # Peek at next arm
                    
                    # Check for sabotage
                    if self._check_sabotage(arm):
                        # Remove sabotaged arm
                        S_m.popleft()
                        self.alive.discard(arm)
                        for S in self.S:
                            try:
                                S.remove(arm)
                            except ValueError:
                                pass
                        continue
                    
                    # No sabotage, pull the arm
                    S_m.rotate(-1)  # Move to back
                    found_arm = True
                    break
            
            if not found_arm:
                if not self.alive:
                    logger.warning(f"No arms left at round {t}!")
                    break
                arm = next(iter(self.alive))
            
            # Pull arm and observe rewards
            result = self.env.pull(arm, asymmetry_type='B')
            
            # Update statistics
            self._update_statistics(arm, result)
            
            # Track regret
            instant_regret = self.env.mu_star - self.env.get_expected_reward(arm)
            self.regret.append(instant_regret)
            self.cumulative_regret += instant_regret
            
            # Periodic logging
            if t % 5000 == 0:
                logger.info(f"Round {t}: Cumulative regret = {self.cumulative_regret:.2f}, "
                          f"Alive arms = {len(self.alive)}, Sabotages = {self.sabotages}")
        
        return self.regret


class mDSEE:
    """
    Algorithm for Problem C: Both Action and Reward Asymmetry
    Modified Doubling Successive Elimination and Exploration
    
    Explores by pulling representatives from each S_m subset intelligently
    rather than blindly cycling through all feasible arms
    """
    
    def __init__(self, env: CombinatorialBanditEnv):
        self.env = env
        self.M = env.M
        self.K = env.K
        self.T = env.T
        self.F = list(env.F)
        
        # Create ordered subsets S_m (arms where player m is active)
        self.S = []
        for m in range(self.M):
            if self.K == 1:
                S_m = [a for a in env.F if a[m] == 1]
            else:
                S_m = [a for a in env.F if a[m] > 0]
            self.S.append(S_m)
        
        # Each player maintains their own empirical estimates
        self.mu_hat = [defaultdict(float) for _ in range(self.M)]
        self.n_pulls = [defaultdict(int) for _ in range(self.M)]
        
        self.regret = []
        self.cumulative_regret = 0
        
        # Define exploration function f(lambda) = 2^lambda
        self.f = lambda l: 2 ** l
        
        # Track which representatives to pull from each S_m
        self.rep_indices = [0] * self.M
    
    def run(self):
        """Run mDSEE algorithm with proper S_m exploration"""
        logger.info("\n" + "="*60)
        logger.info("STARTING PROBLEM C (mDSEE - BOTH ASYMMETRIES)")
        logger.info("="*60)
        
        t = 1
        lambda_val = 1
        
        while t <= self.T:
            # Exploration phase - pull representatives from each S_m
            exploration_rounds = min(self.f(lambda_val), self.T - t + 1)
            logger.info(f"Epoch {lambda_val}: Exploration for {exploration_rounds} rounds")
            
            # We need to pull f(λ) times from representatives of each S_m
            # Distribute the rounds across the M subsets
            rounds_per_subset = exploration_rounds // self.M
            extra_rounds = exploration_rounds % self.M
            
            for m in range(self.M):
                if not self.S[m]:  # Skip if no arms for this player
                    continue
                    
                # Determine how many rounds for this subset
                subset_rounds = rounds_per_subset + (1 if m < extra_rounds else 0)
                
                for round_idx in range(subset_rounds):
                    if t > self.T:
                        break
                    
                    # Pull a representative from S_m
                    # Use round-robin within each S_m to ensure coverage
                    arm_idx = self.rep_indices[m] % len(self.S[m])
                    arm = self.S[m][arm_idx]
                    self.rep_indices[m] += 1
                    
                    # Pull the arm
                    result = self.env.pull(arm, asymmetry_type='C')
                    
                    # Each player updates their own estimates
                    for player in range(self.M):
                        self.n_pulls[player][arm] += 1
                        old_mean = self.mu_hat[player][arm]
                        reward = result['player_rewards'][player]
                        self.mu_hat[player][arm] += (reward - old_mean) / self.n_pulls[player][arm]
                    
                    # Track regret
                    instant_regret = self.env.mu_star - self.env.get_expected_reward(arm)
                    self.regret.append(instant_regret)
                    self.cumulative_regret += instant_regret
                    t += 1
            
            if t > self.T:
                break
            
            # Commit phase - each player picks their best arm
            player_choices = []
            for player in range(self.M):
                if self.mu_hat[player]:
                    # Find the arm with highest empirical mean for this player
                    best_arm = max(self.mu_hat[player].keys(), 
                                 key=lambda a: self.mu_hat[player][a])
                else:
                    # No samples yet, pick first feasible arm
                    best_arm = self.F[0]
                player_choices.append(best_arm)
            
            # Find consensus arm (most common choice)
            # If no consensus, use the arm chosen by most players
            arm_counts = Counter(player_choices)
            commit_arm = arm_counts.most_common(1)[0][0]
            
            # Commit until next power of 2
            next_power = 2 ** (int(np.log2(t)) + 1)
            commit_rounds = min(next_power - t, self.T - t + 1)
            
            logger.info(f"Committing to arm {commit_arm} for {commit_rounds} rounds")
            
            for _ in range(commit_rounds):
                if t > self.T:
                    break
                
                result = self.env.pull(commit_arm, asymmetry_type='C')
                
                # Continue updating estimates even during commit
                for player in range(self.M):
                    self.n_pulls[player][commit_arm] += 1
                    old_mean = self.mu_hat[player][commit_arm]
                    reward = result['player_rewards'][player]
                    self.mu_hat[player][commit_arm] += (reward - old_mean) / self.n_pulls[player][commit_arm]
                
                # Track regret
                instant_regret = self.env.mu_star - self.env.get_expected_reward(commit_arm)
                self.regret.append(instant_regret)
                self.cumulative_regret += instant_regret
                t += 1
            
            lambda_val += 1
            
            # Log progress
            if t % 10000 == 0:
                logger.info(f"Round {t}: Cumulative regret = {self.cumulative_regret:.2f}")
        
        logger.info(f"Final cumulative regret for Problem C: {self.cumulative_regret:.2f}")
        return self.regret


def run_single_experiment(M=5, K=1, T=200000, subset_pct=0.6, seed=42):
    """Run a single experiment with all three problem types"""
    config = ExperimentConfig(M=M, K=K, T=T, subset_pct=subset_pct, seed=seed)
    
    # Create three separate environments with the same configuration
    # This ensures each algorithm gets fresh, independent reward samples
    env_a = CombinatorialBanditEnv(config)
    env_b = CombinatorialBanditEnv(config)
    env_c = CombinatorialBanditEnv(config)
    
    # Run Problem A
    algo_a = mCombinatorialUCB_A(env_a)
    regret_a = algo_a.run()
    
    # Run Problem B  
    algo_b = mCombinatorialUCB_B(env_b)
    regret_b = algo_b.run()
    
    # Run Problem C
    algo_c = mDSEE(env_c)
    regret_c = algo_c.run()
    
    return {
        'A': np.cumsum(regret_a),
        'B': np.cumsum(regret_b),
        'C': np.cumsum(regret_c)
    }


def run_experiments(num_runs=10, start_seed=42):
    """Run multiple experiments and aggregate results"""
    M, K, T = 4, 3, 500000
    subset_pct = 0.2
    
    results = {'A': [], 'B': [], 'C': []}
    
    for run in range(num_runs):
        seed = start_seed + run
        logger.info(f"\n{'='*60}")
        logger.info(f"Starting Run {run+1}/{num_runs} with seed {seed}")
        logger.info(f"{'='*60}")
        
        # Run all three algorithms
        exp_results = run_single_experiment(M, K, T, subset_pct, seed)
        results['A'].append(exp_results['A'])
        results['B'].append(exp_results['B'])
        results['C'].append(exp_results['C'])
    
    # Plot results
    plot_results(results, num_runs)
    
    return results


def plot_results(results, num_runs):
    """Plot mean regret curves with standard deviation bands"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Compute means and stds (handle different lengths)
    means = {}
    stds = {}
    
    for key in ['A', 'B', 'C']:
        # Find minimum length across all runs
        min_len = min(len(r) for r in results[key])
        # Truncate all to same length
        truncated = [r[:min_len] for r in results[key]]
        stacked = np.array(truncated)
        means[key] = stacked.mean(axis=0)
        stds[key] = stacked.std(axis=0)
    
    # Cumulative regret
    for label, color in [('A', 'blue'), ('B', 'red'), ('C', 'green')]:
        ax1.plot(means[label], label=f'Problem {label} (mean)', linewidth=2, color=color)
        ax1.fill_between(np.arange(len(means[label])),
                        means[label] - stds[label],
                        means[label] + stds[label],
                        alpha=0.2, color=color)
    
    ax1.set_xlabel('Round')
    ax1.set_ylabel('Cumulative Regret')
    ax1.set_title(f'Cumulative Regret (Mean ± 1 SD) over {num_runs} runs - Beta Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Per-round regret (smoothed)
    window = 100
    for label, color in [('A', 'blue'), ('B', 'red'), ('C', 'green')]:
        if len(means[label]) > window:
            per_round = np.diff(means[label], prepend=0)
            smoothed = np.convolve(per_round, np.ones(window)/window, mode='valid')
            ax2.plot(smoothed, label=f'Problem {label}', linewidth=2, alpha=0.8, color=color)
    
    ax2.set_xlabel('Round')
    ax2.set_ylabel(f'Per-round Regret ({window}-round Moving Average)')
    ax2.set_title(f'Per-round Regret (Smoothed) - Beta Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('combinatorial_bandits_beta_results.png', dpi=150)
    plt.show()
    
    # Print final statistics
    print("\n" + "="*60)
    print(f"FINAL RESULTS (Beta distribution, concentration={10})")
    print("="*60)
    print(f"{'Problem':<10} {'Mean Final Regret':<20} {'Std Dev':<15} {'Sabotages/Epochs'}")
    print("-"*60)
    
    for label in ['A', 'B', 'C']:
        final_regrets = [r[-1] for r in results[label]]
        mean_final = np.mean(final_regrets)
        std_final = np.std(final_regrets)
        
        extra_info = ""
        if label == 'B':
            extra_info = "(with sabotage)"
        elif label == 'C':
            extra_info = "(mDSEE)"
            
        print(f"Problem {label:<2} {mean_final:>15.2f} ± {std_final:>10.2f}  {extra_info}")
    
    print("="*60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    results = run_experiments(num_runs=10, start_seed=42)