import numpy as np
import random
from typing import List, Tuple, Dict, Any
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# We import the GeneticAlgorithm from core.ga_engine
try:
    from core.ga_engine import GeneticAlgorithm
except ImportError:
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from core.ga_engine import GeneticAlgorithm

class FeatureSelectionGA:
    """
    Wraps Genetic Algorithm for Feature Selection in Machine Learning.
    Uses binary chromosome representation:
    - 1: Feature is selected
    - 0: Feature is discarded
    """
    def __init__(
        self,
        dataset_name: str = 'breast_cancer',
        model_type: str = 'svm',
        alpha: float = 0.9,  # Weight for model performance vs feature reduction
        cv_folds: int = 3
    ):
        self.dataset_name = dataset_name
        self.model_type = model_type
        self.alpha = alpha
        self.cv_folds = cv_folds
        
        # Load dataset
        if dataset_name == 'breast_cancer':
            data = load_breast_cancer()
            self.X = data.data
            self.y = data.target
            self.feature_names = list(data.feature_names)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
            
        # Scale features
        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(self.X)
        self.num_features = self.X.shape[1]

    def get_model(self) -> Any:
        """Returns the classifier instance based on model_type."""
        if self.model_type == 'svm':
            return SVC(kernel='linear', C=1.0, random_state=42)
        elif self.model_type == 'random_forest':
            return RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def generate_random_chromosome(self) -> List[int]:
        """Generates a random binary chromosome representation."""
        # Ensure at least a few features are active (not all zeros)
        chromosome = [random.choice([0, 1]) for _ in range(self.num_features)]
        if sum(chromosome) == 0:
            chromosome[random.randint(0, self.num_features - 1)] = 1
        return chromosome

    def fitness_function(self, chromosome: List[int]) -> float:
        """
        Fitness evaluation:
        Fitness = alpha * Cross-Val Accuracy + (1 - alpha) * Feature Sparsity (percentage of features dropped)
        """
        selected_indices = [i for i, gene in enumerate(chromosome) if gene == 1]
        
        # If no features are selected, return fitness 0
        if not selected_indices:
            return 0.0
            
        # Extract selected feature columns
        X_selected = self.X_scaled[:, selected_indices]
        
        # Evaluate model with cross-validation
        model = self.get_model()
        try:
            scores = cross_val_score(model, X_selected, self.y, cv=self.cv_folds, scoring='accuracy')
            accuracy = np.mean(scores)
        except Exception:
            # Handle potential model fitting errors (e.g., if data is singular)
            accuracy = 0.0
            
        # Sparsity score: what fraction of features was discarded?
        sparsity = 1.0 - (len(selected_indices) / self.num_features)
        
        # Combine accuracy and sparsity
        fitness = (self.alpha * accuracy) + ((1.0 - self.alpha) * sparsity)
        return fitness

    @staticmethod
    def crossover(parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """Performs uniform crossover between two parents."""
        child1 = []
        child2 = []
        for g1, g2 in zip(parent1, parent2):
            if random.random() < 0.5:
                child1.append(g1)
                child2.append(g2)
            else:
                child1.append(g2)
                child2.append(g1)
        return child1, child2

    @staticmethod
    def mutate(chromosome: List[int], mutation_rate: float) -> List[int]:
        """Bit-flip mutation operator."""
        mutated = []
        for gene in chromosome:
            if random.random() < mutation_rate:
                # Flip the bit
                mutated.append(1 - gene)
            else:
                mutated.append(gene)
        # Ensure at least one feature remains selected
        if sum(mutated) == 0:
            mutated[random.randint(0, len(mutated) - 1)] = 1
        return mutated

    def evaluate_chromosome(self, chromosome: List[int]) -> Dict[str, Any]:
        """Runs a complete test and evaluation on a specific chromosome."""
        selected_indices = [i for i, gene in enumerate(chromosome) if gene == 1]
        selected_names = [self.feature_names[i] for i in selected_indices]
        
        # If no features selected, return null evaluations
        if not selected_indices:
            return {"accuracy": 0.0, "num_features": 0, "features": []}
            
        X_selected = self.X_scaled[:, selected_indices]
        model = self.get_model()
        scores = cross_val_score(model, X_selected, self.y, cv=5, scoring='accuracy')
        
        return {
            "accuracy": np.mean(scores),
            "num_features": len(selected_indices),
            "features": selected_names
        }

    def run_ga(
        self,
        population_size: int = 20,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.05,
        generations: int = 15,
        elitism_size: int = 1,
        selection_type: str = 'tournament',
        tournament_size: int = 3,
        callback: Any = None
    ) -> Tuple[List[int], float, Dict[str, Any]]:
        """Initializes and runs the GA search for feature selection."""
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
        
        # Evaluate baseline performance (using all features)
        baseline_score = np.mean(
            cross_val_score(self.get_model(), self.X_scaled, self.y, cv=5, scoring='accuracy')
        )
        
        best_eval = self.evaluate_chromosome(best_chromosome)
        
        summary = {
            'baseline_accuracy': baseline_score,
            'optimized_accuracy': best_eval['accuracy'],
            'num_features_before': self.num_features,
            'num_features_after': best_eval['num_features'],
            'selected_features': best_eval['features'],
            'history': ga.history
        }
        
        return best_chromosome, best_fitness, summary

if __name__ == '__main__':
    print("Testing GA Feature Selection on Breast Cancer dataset...")
    selector = FeatureSelectionGA(model_type='svm', alpha=0.9)
    best_chrom, best_fit, summary = selector.run_ga(
        population_size=20,
        generations=10,
        mutation_rate=0.05
    )
    print("\n--- GA Feature Selection Complete ---")
    print(f"Baseline Accuracy (All {summary['num_features_before']} Features): {summary['baseline_accuracy']:.4f}")
    print(f"Optimized Accuracy ({summary['num_features_after']} Features): {summary['optimized_accuracy']:.4f}")
    print(f"Reduction: {((summary['num_features_before'] - summary['num_features_after']) / summary['num_features_before'])*100:.1f}%")
    print("Selected Features:", summary['selected_features'])
