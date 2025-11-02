"""
Genetic Algorithm Feature Selection Engine
Implements GA to find optimal feature subsets
"""

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import logging
from typing import List, Tuple, Dict
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeneticFeatureSelector:
    """
    Genetic Algorithm for feature selection
    
    Chromosome Representation:
    - Binary encoding: [1, 0, 1, 0, ...] where 1 = feature selected, 0 = not selected
    - Length = number of features
    """
    
    def __init__(
        self,
        population_size=50,
        generations=100,
        mutation_rate=0.1,
        crossover_rate=0.8,
        elite_size=2,
        min_features=1,
        tournament_size=3,
        cv_folds=5,
        model=None,
        random_state=42
    ):
        """
        Initialize GA parameters
        
        Args:
            population_size: Number of chromosomes in population
            generations: Number of generations to evolve
            mutation_rate: Probability of gene mutation
            crossover_rate: Probability of crossover
            elite_size: Number of best individuals to preserve
            min_features: Minimum number of features to select
            tournament_size: Size for tournament selection
            cv_folds: Cross-validation folds for fitness evaluation
            model: ML model for evaluation (default: RandomForest)
            random_state: Random seed for reproducibility
        """
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.min_features = min_features
        self.tournament_size = tournament_size
        self.cv_folds = cv_folds
        self.model = model if model else RandomForestClassifier(n_estimators=50, random_state=random_state)
        self.random_state = random_state
        np.random.seed(random_state)
        
        # Evolution tracking
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.feature_count_history = []
        self.best_chromosome = None
        self.best_fitness = -np.inf
        
    def initialize_population(self, n_features: int) -> np.ndarray:
        """
        Create initial population with random chromosomes
        
        Args:
            n_features: Number of features in dataset
            
        Returns:
            Population array of shape (population_size, n_features)
        """
        population = np.random.randint(0, 2, size=(self.population_size, n_features))
        
        # Ensure at least min_features are selected in each chromosome
        for i in range(self.population_size):
            if np.sum(population[i]) < self.min_features:
                indices = np.random.choice(n_features, self.min_features, replace=False)
                population[i][indices] = 1
        
        logger.info(f"Initialized population: {population.shape}")
        return population
    
    def calculate_fitness(
        self,
        chromosome: np.ndarray,
        X_train: np.ndarray,
        y_train: np.ndarray,
        alpha: float = 0.99
    ) -> float:
        """
        Calculate fitness of a chromosome
        
        Fitness = alpha * accuracy - (1 - alpha) * (num_features / total_features)
        This balances accuracy with feature reduction
        
        Args:
            chromosome: Binary array representing feature selection
            X_train: Training features
            y_train: Training labels
            alpha: Weight for accuracy vs feature count (0 to 1)
            
        Returns:
            Fitness score
        """
        selected_features = np.where(chromosome == 1)[0]
        
        if len(selected_features) == 0:
            return 0.0
        
        X_selected = X_train[:, selected_features]
        
        try:
            # Use cross-validation for robust fitness estimation
            scores = cross_val_score(
                self.model,
                X_selected,
                y_train,
                cv=self.cv_folds,
                scoring='accuracy',
                n_jobs=-1
            )
            accuracy = np.mean(scores)
            
            # Penalty for too many features
            feature_ratio = len(selected_features) / len(chromosome)
            fitness = alpha * accuracy - (1 - alpha) * feature_ratio
            
            return fitness
            
        except Exception as e:
            logger.warning(f"Fitness calculation error: {str(e)}")
            return 0.0
    
    def evaluate_population(
        self,
        population: np.ndarray,
        X_train: np.ndarray,
        y_train: np.ndarray
    ) -> np.ndarray:
        """
        Evaluate fitness for entire population
        
        Returns:
            Array of fitness scores
        """
        fitness_scores = np.array([
            self.calculate_fitness(chromosome, X_train, y_train)
            for chromosome in population
        ])
        return fitness_scores
    
    def tournament_selection(
        self,
        population: np.ndarray,
        fitness_scores: np.ndarray
    ) -> np.ndarray:
        """
        Select parent using tournament selection
        
        Returns:
            Selected chromosome
        """
        indices = np.random.choice(len(population), self.tournament_size, replace=False)
        tournament_fitness = fitness_scores[indices]
        winner_index = indices[np.argmax(tournament_fitness)]
        return population[winner_index].copy()
    
    def crossover(
        self,
        parent1: np.ndarray,
        parent2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform single-point crossover
        
        Returns:
            Two offspring chromosomes
        """
        if np.random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        point = np.random.randint(1, len(parent1))
        offspring1 = np.concatenate([parent1[:point], parent2[point:]])
        offspring2 = np.concatenate([parent2[:point], parent1[point:]])
        
        return offspring1, offspring2
    
    def mutate(self, chromosome: np.ndarray) -> np.ndarray:
        """
        Perform bit-flip mutation
        
        Returns:
            Mutated chromosome
        """
        mutated = chromosome.copy()
        
        for i in range(len(mutated)):
            if np.random.random() < self.mutation_rate:
                mutated[i] = 1 - mutated[i]  # Flip bit
        
        # Ensure minimum features
        if np.sum(mutated) < self.min_features:
            indices = np.random.choice(len(mutated), self.min_features, replace=False)
            mutated[indices] = 1
        
        return mutated
    
    def evolve(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: List[str] = None
    ) -> Dict:
        """
        Main evolution loop
        
        Returns:
            Dictionary with evolution results
        """
        n_features = X_train.shape[1]
        start_time = time.time()
        
        # Initialize population
        population = self.initialize_population(n_features)
        
        logger.info(f"Starting evolution: {self.generations} generations")
        
        for generation in range(self.generations):
            # Evaluate fitness
            fitness_scores = self.evaluate_population(population, X_train, y_train)
            
            # Track best solution
            best_idx = np.argmax(fitness_scores)
            if fitness_scores[best_idx] > self.best_fitness:
                self.best_fitness = fitness_scores[best_idx]
                self.best_chromosome = population[best_idx].copy()
            
            # Track statistics
            self.best_fitness_history.append(fitness_scores[best_idx])
            self.avg_fitness_history.append(np.mean(fitness_scores))
            self.feature_count_history.append(np.sum(self.best_chromosome))
            
            if (generation + 1) % 10 == 0:
                logger.info(
                    f"Generation {generation + 1}/{self.generations} | "
                    f"Best Fitness: {fitness_scores[best_idx]:.4f} | "
                    f"Features: {int(np.sum(self.best_chromosome))}"
                )
            
            # Create new population
            new_population = []
            
            # Elitism: preserve best individuals
            elite_indices = np.argsort(fitness_scores)[-self.elite_size:]
            for idx in elite_indices:
                new_population.append(population[idx].copy())
            
            # Generate offspring
            while len(new_population) < self.population_size:
                parent1 = self.tournament_selection(population, fitness_scores)
                parent2 = self.tournament_selection(population, fitness_scores)
                
                offspring1, offspring2 = self.crossover(parent1, parent2)
                
                offspring1 = self.mutate(offspring1)
                offspring2 = self.mutate(offspring2)
                
                new_population.extend([offspring1, offspring2])
            
            population = np.array(new_population[:self.population_size])
        
        elapsed_time = time.time() - start_time
        
        # Get selected features
        selected_indices = np.where(self.best_chromosome == 1)[0]
        selected_features = [feature_names[i] if feature_names else f"Feature_{i}" 
                           for i in selected_indices]
        
        logger.info(f"Evolution complete in {elapsed_time:.2f}s")
        logger.info(f"Best fitness: {self.best_fitness:.4f}")
        logger.info(f"Selected {len(selected_features)} features")
        
        return {
            'best_chromosome': self.best_chromosome,
            'best_fitness': self.best_fitness,
            'selected_features': selected_features,
            'selected_indices': selected_indices.tolist(),
            'num_features': len(selected_features),
            'fitness_history': self.best_fitness_history,
            'avg_fitness_history': self.avg_fitness_history,
            'feature_count_history': self.feature_count_history,
            'elapsed_time': elapsed_time
        }
    
    def evaluate_selected_features(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        """
        Evaluate model performance with selected features
        
        Returns:
            Dictionary with performance metrics
        """
        selected_indices = np.where(self.best_chromosome == 1)[0]
        
        X_train_selected = X_train[:, selected_indices]
        X_test_selected = X_test[:, selected_indices]
        
        # Train and evaluate
        self.model.fit(X_train_selected, y_train)
        y_pred = self.model.predict(X_test_selected)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        
        logger.info(f"Test Accuracy: {metrics['accuracy']:.4f}")
        
        return metrics


if __name__ == "__main__":
    print("GA Feature Selector Ready")