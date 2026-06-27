import numpy as np
import random
import time
from typing import List, Tuple, Dict, Any
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from core.ga_engine import GeneticAlgorithm
except ImportError:
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from core.ga_engine import GeneticAlgorithm

class HyperparamTuningGA:
    """
    Optimizes hyperparameters for Support Vector Classification (SVC) using Genetic Algorithms.
    Chromosome representation:
    - Gene 0: C (float, continuous in log-scale [0.01, 100.0])
    - Gene 1: gamma (float, continuous in log-scale [0.0001, 10.0])
    - Gene 2: kernel (categorical: 'linear', 'rbf', 'poly', 'sigmoid')
    """
    def __init__(self, dataset_name: str = 'breast_cancer', cv_folds: int = 3):
        self.dataset_name = dataset_name
        self.cv_folds = cv_folds
        
        # Load dataset
        if dataset_name == 'breast_cancer':
            data = load_breast_cancer()
            self.X = data.data
            self.y = data.target
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
            
        # Scale features for SVM
        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(self.X)
        
        # Define categorical options for kernel
        self.kernels = ['linear', 'rbf', 'poly', 'sigmoid']

    def generate_random_chromosome(self) -> Dict[str, Any]:
        """Generates a random chromosome representation of hyperparameters."""
        return {
            'C': 10 ** random.uniform(-2, 2),          # 0.01 to 100.0 in log scale
            'gamma': 10 ** random.uniform(-4, 1),      # 0.0001 to 10.0 in log scale
            'kernel': random.choice(self.kernels)
        }

    def fitness_function(self, chromosome: Dict[str, Any]) -> float:
        """
        Fitness evaluation:
        Returns cross-validated accuracy of the model trained with candidate parameters.
        """
        try:
            model = SVC(
                C=chromosome['C'],
                gamma=chromosome['gamma'],
                kernel=chromosome['kernel'],
                random_state=42
            )
            # Evaluate using cross validation
            scores = cross_val_score(model, self.X_scaled, self.y, cv=self.cv_folds, scoring='accuracy')
            return float(np.mean(scores))
        except Exception:
            # Return 0 in case of failure (e.g. invalid parameter combination)
            return 0.0

    def crossover(self, parent1: Dict[str, Any], parent2: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Uniform crossover for structured dictionary genes."""
        child1 = {}
        child2 = {}
        
        for key in ['C', 'gamma', 'kernel']:
            if random.random() < 0.5:
                child1[key] = parent1[key]
                child2[key] = parent2[key]
            else:
                child1[key] = parent2[key]
                child2[key] = parent1[key]
                
        return child1, child2

    def mutate(self, chromosome: Dict[str, Any], mutation_rate: float) -> Dict[str, Any]:
        """Mutates numerical parameters using log-scale Gaussian noise, and categorical via random choice."""
        mutated = chromosome.copy()
        
        # Mutate C
        if random.random() < mutation_rate:
            if random.random() < 0.2:
                mutated['C'] = 10 ** random.uniform(-2, 2)  # Reset
            else:
                log_c = np.log10(mutated['C']) + random.gauss(0, 0.5)
                mutated['C'] = float(np.clip(10 ** log_c, 0.01, 100.0))
                
        # Mutate gamma
        if random.random() < mutation_rate:
            if random.random() < 0.2:
                mutated['gamma'] = 10 ** random.uniform(-4, 1)  # Reset
            else:
                log_g = np.log10(mutated['gamma']) + random.gauss(0, 0.5)
                mutated['gamma'] = float(np.clip(10 ** log_g, 0.0001, 10.0))
                
        # Mutate kernel
        if random.random() < mutation_rate:
            mutated['kernel'] = random.choice(self.kernels)
            
        return mutated

    def run_random_search(self, num_iterations: int) -> Tuple[Dict[str, Any], float, float]:
        """
        Runs Random Search as a baseline comparison.
        Returns best parameters, best accuracy, and execution time.
        """
        start_time = time.time()
        best_fit = 0.0
        best_params = {}
        
        for _ in range(num_iterations):
            cand = self.generate_random_chromosome()
            fit = self.fitness_function(cand)
            if fit > best_fit:
                best_fit = fit
                best_params = cand
                
        duration = time.time() - start_time
        return best_params, best_fit, duration

    def run_ga(
        self,
        population_size: int = 15,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.15,
        generations: int = 10,
        elitism_size: int = 1,
        selection_type: str = 'tournament',
        tournament_size: int = 3,
        callback: Any = None
    ) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
        """Initializes and runs the GA search for hyperparameter optimization."""
        start_time = time.time()
        
        ga = GeneticAlgorithm(
            population_size=population_size,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            generations=generations,
            elitism_size=elitism_size,
            selection_type=selection_type,
            tournament_size=tournament_size
        )
        
        best_chromosome, best_fitness = ga.run(
            chromosome_generator=self.generate_random_chromosome,
            fitness_func=self.fitness_function,
            crossover_func=self.crossover,
            mutate_func=self.mutate,
            generation_callback=callback
        )
        
        duration = time.time() - start_time
        
        # Compare with Random Search using equivalent budget (population_size * generations)
        budget = population_size * generations
        rs_params, rs_score, rs_time = self.run_random_search(budget)
        
        summary = {
            'best_params': best_chromosome,
            'best_accuracy': best_fitness,
            'ga_time': duration,
            'rs_params': rs_params,
            'rs_accuracy': rs_score,
            'rs_time': rs_time,
            'history': ga.history
        }
        
        return best_chromosome, best_fitness, summary

if __name__ == '__main__':
    print("Testing GA Hyperparameter Optimization for SVM...")
    optimizer = HyperparamTuningGA()
    best_params, best_fit, summary = optimizer.run_ga(
        population_size=12,
        generations=8,
        mutation_rate=0.2
    )
    print("\n--- GA Hyperparameter Optimization Complete ---")
    print(f"GA Best Accuracy: {summary['best_accuracy']:.4f} (Time: {summary['ga_time']:.2f}s)")
    print(f"GA Best Params: C={summary['best_params']['C']:.4f}, gamma={summary['best_params']['gamma']:.4f}, kernel='{summary['best_params']['kernel']}'")
    print("-" * 50)
    print(f"Random Search Best Accuracy: {summary['rs_accuracy']:.4f} (Time: {summary['rs_time']:.2f}s)")
    print(f"Random Search Best Params: C={summary['rs_params']['C']:.4f}, gamma={summary['rs_params']['gamma']:.4f}, kernel='{summary['rs_params']['kernel']}'")
