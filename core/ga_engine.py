import numpy as np
import random
from typing import List, Callable, Tuple, Any, Dict

class GeneticAlgorithm:
    """
    A generic, modular Genetic Algorithm engine designed for optimization tasks.
    It separates the evolution control loop from the representation-specific operators
    (generation, crossover, mutation, and evaluation), making it highly reusable.
    """
    def __init__(
        self,
        population_size: int,
        crossover_rate: float,
        mutation_rate: float,
        generations: int,
        elitism_size: int = 1,
        selection_type: str = 'tournament',
        tournament_size: int = 3
    ):
        self.population_size = population_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.generations = generations
        self.elitism_size = elitism_size
        self.selection_type = selection_type
        self.tournament_size = tournament_size
        
        # History metrics for plotting and evaluation
        self.history = {
            'best_fitness': [],
            'avg_fitness': [],
            'worst_fitness': [],
            'best_chromosomes': []
        }

    def run(
        self,
        chromosome_generator: Callable[[], Any],
        fitness_func: Callable[[Any], float],
        crossover_func: Callable[[Any, Any], Tuple[Any, Any]],
        mutate_func: Callable[[Any, float], Any],
        generation_callback: Callable[[int, Any, float, Dict[str, List[float]]], None] = None
    ) -> Tuple[Any, float]:
        """
        Runs the genetic algorithm optimization loop.
        
        Parameters:
        -----------
        chromosome_generator: Callable
            A function that generates a random chromosome.
        fitness_func: Callable
            A function that takes a chromosome and returns its fitness (higher is better).
        crossover_func: Callable
            A function that performs crossover on two parents and returns two offspring.
        mutate_func: Callable
            A function that takes a chromosome and a mutation rate and returns the mutated chromosome.
        generation_callback: Callable
            An optional callback called at the end of each generation, passing:
            (generation_number, best_chromosome, best_fitness, history_dict)
            Useful for real-time dashboard plotting.
            
        Returns:
        --------
        best_chromosome: Any
            The best individual found across all generations.
        best_fitness: float
            The fitness of the best individual.
        """
        self.history = {
            'best_fitness': [],
            'avg_fitness': [],
            'worst_fitness': [],
            'best_chromosomes': []
        }

        # 1. Initialize Population
        population = [chromosome_generator() for _ in range(self.population_size)]
        
        for gen in range(self.generations):
            # 2. Evaluate Fitness
            fitnesses = [fitness_func(ind) for ind in population]
            
            # Pair individuals with their fitness
            paired = list(zip(population, fitnesses))
            # Sort by fitness descending (higher fitness is better)
            paired.sort(key=lambda x: x[1], reverse=True)
            
            # Unzip sorted population and fitnesses
            sorted_population = [x[0] for x in paired]
            sorted_fitnesses = [x[1] for x in paired]
            
            # Record generation metrics
            best_ind = sorted_population[0]
            best_fit = sorted_fitnesses[0]
            avg_fit = np.mean(sorted_fitnesses)
            worst_fit = sorted_fitnesses[-1]
            
            self.history['best_fitness'].append(best_fit)
            self.history['avg_fitness'].append(avg_fit)
            self.history['worst_fitness'].append(worst_fit)
            self.history['best_chromosomes'].append(best_ind)
            
            # Call generation callback if provided (useful for Streamlit UI updates)
            if generation_callback:
                generation_callback(gen, best_ind, best_fit, self.history)
                
            # If we've reached the last generation, we don't need to build a new population
            if gen == self.generations - 1:
                break
                
            # 3. Create next generation
            next_generation = []
            
            # Elitism: carry over the best individuals directly
            if self.elitism_size > 0:
                next_generation.extend(sorted_population[:self.elitism_size])
                
            # Selection, Crossover, and Mutation loop
            while len(next_generation) < self.population_size:
                # Select parents
                p1 = self._select(sorted_population, sorted_fitnesses)
                p2 = self._select(sorted_population, sorted_fitnesses)
                
                # Crossover
                if random.random() < self.crossover_rate:
                    c1, c2 = crossover_func(p1, p2)
                else:
                    c1, c2 = p1, p2
                    
                # Mutation
                c1 = mutate_func(c1, self.mutation_rate)
                c2 = mutate_func(c2, self.mutation_rate)
                
                next_generation.append(c1)
                # Check population size bounds in case of odd population size
                if len(next_generation) < self.population_size:
                    next_generation.append(c2)
                    
            population = next_generation
            
        # Return best individual found
        final_best_chromosome = self.history['best_chromosomes'][np.argmax(self.history['best_fitness'])]
        final_best_fitness = max(self.history['best_fitness'])
        return final_best_chromosome, final_best_fitness

    def _select(self, population: List[Any], fitnesses: List[float]) -> Any:
        """
        Helper method to select a parent based on the configured selection type.
        """
        if self.selection_type == 'tournament':
            return self._tournament_selection(population)
        elif self.selection_type == 'roulette':
            return self._roulette_wheel_selection(population, fitnesses)
        else:
            # Default fallback
            return random.choice(population)

    def _tournament_selection(self, population: List[Any]) -> Any:
        """
        Selects the best individual among a random sample of size tournament_size.
        """
        # Pick random indices
        selected_indices = random.sample(range(len(population)), self.tournament_size)
        # Find index with best fitness (since population is sorted descending, smaller index is better)
        best_index = min(selected_indices)
        return population[best_index]

    def _roulette_wheel_selection(self, population: List[Any], fitnesses: List[float]) -> Any:
        """
        Selects an individual with probability proportional to its fitness.
        Adjusts for negative fitnesses using min value shifting.
        """
        min_fit = min(fitnesses)
        
        # Shift fitnesses so all values are positive to avoid errors with negative scores
        if min_fit < 0:
            shifted_fitnesses = [f - min_fit + 1e-6 for f in fitnesses]
        else:
            shifted_fitnesses = [f + 1e-6 for f in fitnesses]
            
        total_fitness = sum(shifted_fitnesses)
        r = random.uniform(0, total_fitness)
        
        current_sum = 0
        for ind, fit in zip(population, shifted_fitnesses):
            current_sum += fit
            if current_sum >= r:
                return ind
                
        return population[-1]
