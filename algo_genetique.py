"""
Genetic Algorithm for Glass Composition Optimization

This module implements a genetic algorithm to optimize glass compositions based on
predicted physical properties (density, Young's modulus, glass transition temperature,
and melting temperature) using pre-trained neural network models.

Authors: CEMEF
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from random import randint
import logging

# Custom modules for glass data and neural networks
from glassdata import GlassData
from network import NeuralNetwork

# =============================================================================
# GLOBAL CONFIGURATION PARAMETERS
# =============================================================================

# Fitness Function Configuration
# Properties: [density, Young's modulus, glass transition temp, melting temp]
PROPERTY_WEIGHTS = [0.2, 0.3, 0.2, 0.3]  # Relative importance of each property
MINIMIZE_PROPERTIES = [True, False,True,True]  # True=minimize, False=maximize
# Property constraints in physical units [density, Young's modulus, glass transition temp, melting temp]
PENALTY_MIN = [2300.0, 80.0, 723.0, 1473.0]  # Lower bounds: reasonable glass properties
PENALTY_MAX = [2500.0, 110.0, 873.0, 1573.0]  # Upper bounds: target property ranges

# Genetic Algorithm Parameters
N_GENERATIONS=30 # Number of evolution generations
N_POPULATION = 2000  # Population size per generation

# Population Dynamics Rates
SURVIVOR_RATE = 0.2834  # Fraction of best individuals carried forward
PARENT_RATE = 0.436    # Fraction eligible for reproduction
CHILD_RATE = 0.5111     # Fraction of new population from reproduction
MUTATION_RATE = 0.423  # Fraction of population to mutate
IMMIGRATION_RATE = 1 - SURVIVOR_RATE - CHILD_RATE  # Random new individuals

# Selection Strategy Configuration  
SELECTION_STRATEGIES = ['2by2', 'tournament']
N_TOURNAMENT = 3  # Tournament size for tournament selection
SELECTION_STRATEGY = SELECTION_STRATEGIES[0]  # Use tournament selection

# Mutation Parameters
MUTATION_EPSILON = 0.1531  # Mutation step size

# Crossover Parameters
# α = 0.5: Recommended 
# α = 0.3: More conservative, faster convergence
# α = 0.7: More exploratory, slower convergence
BLX_ALPHA = 0.3776  # Alpha parameter for BLX-alpha crossover

# Derived Parameters (calculated from above)
N_PARENTS = int(PARENT_RATE * N_POPULATION)
N_CHILDREN = int(CHILD_RATE * N_POPULATION)
N_MUTANTS = int(MUTATION_RATE * N_POPULATION)

# Available Materials (subset of 20 possible oxides)
AVAILABLE_MATERIALS = ['SiO2',
                       'Al2O3',
                       'MgO',
                       'CaO',
                       'BaO',
                       'Na2O',
                       'K2O',
                       'Li2O',
                       'ZnO',
                       #'La2O3',
                       'TiO2',
                       'ZrO2']

# AVAILABLE_MATERIALS = ['SiO2',
#                        'B2O3',
#                        'Al2O3',
#                        'MgO',
#                        'CaO',
#                        'BaO',
#                        'Li2O',
#                        'Na2O',
#                        'K2O',
#                        'ZnO',
#                         'SrO',
#                         'PbO',
#                         'Fe2O3',
#                         'Y2O3',
#                         'La2O3',
#                         'TiO2',
#                         'GeO2',
#                         'ZrO2',
#                         'P2O5',
#                         'V2O5'
#                         ]

# Composition Constraints Configuration
# Define minimum and maximum constraints for glass composition
# Set 'min' or 'max' to None if no constraint is needed for that direction
COMPOSITION_CONSTRAINTS = {
    'SiO2': {'min': 0.55, 'max': None},     # At least 50% silica (glass former)
    #'Na2O': {'min': 0.1, 'max': None},    # At least 10% sodium oxide (flux)
    # Add more constraints as needed:
    # 'Al2O3': {'min': 0.05, 'max': 0.3},  # Example: 5-30% alumina for workability
    # 'CaO': {'min': None, 'max': 0.15},   # Example: max 15% lime to avoid devitrification
    # 'MgO': {'min': 0.02, 'max': 0.25},   # Example: 2-25% magnesia for durability
    # 'K2O': {'min': None, 'max': 0.05},   # Example: max 5% potash
    'Li2O': {'min': None, 'max': 0.01},   # Example: 1-20% lithia
    # 'ZnO': {'min': None, 'max': 0.1},    # Example: max 10% zinc oxide
}

# Property indices in the data array
PROPERTY_INDICES = {
    'density': 20,
    'youngs_modulus': 21, 
    'glass_transition_temp': 22,
    'melting_temp': 23,
    'fitness': 24
}

# Domain Knowledge for Glass Properties (20 oxides)
# Used in case of default crossover
# Boolean masks indicating which oxides affect which properties
FLUX_OXIDES = [False, 
               False, 
               False, 
               False, 
               False, 
               False, 
               True, 
               True, 
               True, 
               False, 
               False, 
               False, 
               True, 
               False, 
               False, 
               False, 
               False, 
               False, 
               False, 
               False]  # Lower Tm

DURABILITY_OXIDES = [True, 
                     False, 
                     True, 
                     True, 
                     False, 
                     False, 
                     False, 
                     False, 
                     False, 
                     False, 
                     False, 
                     False, 
                     False, 
                     False, 
                     False, 
                     False, 
                     False, 
                     True, 
                     False, 
                     False]  # Increase E

OTHER_OXIDES = [False, 
                False, 
                False, 
                False, 
                False, 
                False, 
                False, 
                False, 
                False, 
                True, 
                False, 
                False, 
                False, 
                False, 
                False, 
                True, 
                False, 
                False, 
                False, 
                False]  # Special handling

# =============================================================================
# GENETIC ALGORITHM FUNCTIONS
# =============================================================================

def parent_choice(parents, strategy):
    """
    Select parent pairs for reproduction using the specified strategy.
    
    Args:
        parents (np.ndarray): Array of candidate parents (already sorted by fitness)
        strategy (str): Selection strategy ('2by2' or 'tournament')
        
    Returns:
        tuple: (moms, dads) arrays of selected parent pairs
    """
    if strategy == '2by2' and N_PARENTS >= 2 * N_CHILDREN:
        # Simple pairing: take adjacent individuals as parent pairs
        dads = parents[::2]
        moms = parents[1::2]
        return (np.array(moms[:N_CHILDREN]), np.array(dads[:N_CHILDREN]))
        
    elif strategy == 'tournament':
        # Tournament selection: select best from random tournaments
        dads = []
        moms = []
        for i in range(N_CHILDREN):
            # Select random candidates for tournament
            tournament_candidates = np.array([parents[i,:] for i in np.random.choice(N_PARENTS, N_CHILDREN)])
            # Select best from first half as dad, best from second half as mom
            dad = tournament_candidates[np.argmax(tournament_candidates[:N_TOURNAMENT, -1])]
            mom = tournament_candidates[np.argmax(tournament_candidates[N_TOURNAMENT:, -1])]
            dads.append(dad)
            moms.append(mom)
        return (np.array(moms), np.array(dads))
    
    # Fallback: random selection
    random_selection = np.array([parents[i] for i in np.random.choice(N_PARENTS, N_CHILDREN * 2)])
    return (np.array(random_selection[N_CHILDREN:]), np.array(random_selection[:N_CHILDREN]))
#end parent_choice

def default_population_selection(generation):
    """
    Select survivors and parents for the next generation.
    
    Args:
        generation (np.ndarray): Current generation sorted by fitness
        
    Returns:
        tuple: (survivors, dads, moms) for creating next generation
    """
    # Select top performers as direct survivors
    survivors = generation[:int(N_POPULATION * SURVIVOR_RATE)]
    
    # Select parents from top portion of population
    dads, moms = parent_choice(generation[:N_PARENTS], SELECTION_STRATEGY)
    
    return survivors, dads, moms 
#end default_population_selection

def default_crossover(mom, dad):
    """
    Intelligent crossover combining domain knowledge about glass properties.
    
    Takes flux components from parent with better melting temperature,
    durability components from parent with better Young's modulus,
    and averages other components.
    
    Args:
        mom (np.ndarray): Mother individuals
        dad (np.ndarray): Father individuals
        
    Returns:
        np.ndarray: Array of child compositions
    """
    children = np.zeros((len(mom), len(mom[0])))
    
    for i in range(N_CHILDREN):
        # Select parent with better Young's modulus (column 21)
        if mom[i, PROPERTY_INDICES['youngs_modulus']] < dad[i, PROPERTY_INDICES['youngs_modulus']]:
            best_E_parent = dad[i]
        else:
            best_E_parent = mom[i]
            
        # Select parent with better (lower) melting temperature (column 23)
        if mom[i, PROPERTY_INDICES['melting_temp']] < dad[i, PROPERTY_INDICES['melting_temp']]:
            best_Tm_parent = mom[i]
        else:
            best_Tm_parent = dad[i]
        
        # Apply domain knowledge for crossover (only to composition part - first 20 columns)
        composition_size = 20
        
        # Create boolean arrays for the composition part only
        flux_mask = np.array(FLUX_OXIDES[:composition_size])
        durability_mask = np.array(DURABILITY_OXIDES[:composition_size]) 
        other_mask = np.array(OTHER_OXIDES[:composition_size])
        
        # Apply crossover rules to composition
        children[i, :composition_size][flux_mask] = best_Tm_parent[:composition_size][flux_mask]
        children[i, :composition_size][durability_mask] = best_E_parent[:composition_size][durability_mask]
        children[i, :composition_size][other_mask] = (mom[i, :composition_size][other_mask] + dad[i, :composition_size][other_mask]) / 2
        
        # Renormalize composition while preserving first component
        composition_sum = np.sum(children[i, 1:composition_size])
        if composition_sum > 0:
            children[i, 1:composition_size] = (1 - children[i, 0]) * children[i, 1:composition_size] / composition_sum
    
    return children

#end default_crossover

def blx_alpha_crossover(mom, dad):
    """
    Blend Crossover (BLX-alpha) for glass composition optimization.
    
    For each oxide component, generates offspring values uniformly distributed
    in the interval [min(p1, p2) - alpha*d, max(p1, p2) + alpha*d]
    where d = |p1 - p2| and alpha controls the exploration range.
    
    Args:
        mom (np.ndarray): Mother individuals
        dad (np.ndarray): Father individuals
        
    Returns:
        np.ndarray: Array of child compositions
    """
    children = np.zeros((len(mom), len(mom[0])))
    composition_size = 20  # Only apply crossover to composition part (first 20 columns)
    
    for i in range(N_CHILDREN):
        # Apply BLX-alpha crossover to composition components only
        for j in range(composition_size):
            parent1_val = mom[i, j]
            parent2_val = dad[i, j]
            
            # Calculate the difference and interval bounds
            min_val = min(parent1_val, parent2_val)
            max_val = max(parent1_val, parent2_val)
            diff = max_val - min_val
            
            # Define the extended interval with alpha expansion
            lower_bound = min_val - BLX_ALPHA * diff
            upper_bound = max_val + BLX_ALPHA * diff
            
            # Ensure bounds are non-negative (compositions must be >= 0)
            lower_bound = max(0.0, lower_bound)
            upper_bound = max(lower_bound, upper_bound)
            
            # Generate random value in the extended interval
            if upper_bound > lower_bound:
                children[i, j] = np.random.uniform(lower_bound, upper_bound)
            else:
                children[i, j] = lower_bound
        
        # Renormalize composition to ensure sum equals 1.0
        composition_sum = np.sum(children[i, :composition_size])
        if composition_sum > 0:
            children[i, :composition_size] = children[i, :composition_size] / composition_sum
        else:
            # Fallback: set equal proportions if sum is zero
            children[i, :composition_size] = 1.0 / composition_size
    
    return children
# end blx_alpha_crossover

def default_mutation(mutants, x_min, x_max):
    """
    Simple mutation: transfer small amount between two random oxides.
    
    Args:
        mutants (np.ndarray): Individuals to mutate
        x_min (np.ndarray): Minimum composition constraints
        x_max (np.ndarray): Maximum composition constraints
        
    Returns:
        np.ndarray: Mutated individuals
    """
    for j in range(N_MUTANTS):
        # Select two different oxides randomly
        oxide_gain = randint(0, 19)
        oxide_lose = randint(0, 19)
        
        # Ensure different oxides selected
        if oxide_lose == oxide_gain:
            oxide_lose = (oxide_lose + 1) % 20
        
        gain_amount = mutants[j, oxide_gain]
        lose_amount = mutants[j, oxide_lose]
        
        # Apply mutation if within bounds
        if (lose_amount > MUTATION_EPSILON + x_min[j]) and (gain_amount < x_max[j] - MUTATION_EPSILON):
            mutants[j, oxide_gain] += MUTATION_EPSILON
            mutants[j, oxide_lose] -= MUTATION_EPSILON
    
    return mutants
#end default_mutation

def vector_mutation(mutants, x_min, x_max):
    """
    Advanced vector-based mutation with constraint projection.
    
    Adds a small random normalized vector to composition and projects back
    to valid composition space through iterative clipping and renormalization.
    
    Args:
        mutants (np.ndarray): Individuals to mutate  
        x_min (np.ndarray): Minimum composition constraints
        x_max (np.ndarray): Maximum composition constraints
        
    Returns:
        np.ndarray: Mutated individuals
    """
    for j in range(N_MUTANTS):
        # Generate random perturbation vector
        perturbation = np.random.rand(20) - 0.5
        perturbation = perturbation / np.linalg.norm(perturbation) * MUTATION_EPSILON
        
        # Apply perturbation to composition (first 20 components)
        mutants[j, :20] += perturbation
        
        # Project back to valid composition space (iterative constraint satisfaction)
        for _ in range(5):
            # Clip to proportional bounds
            composition_sum = np.sum(mutants[j, :20])
            mutants[j, :20] = np.clip(
                mutants[j, :20],
                x_min * composition_sum,
                x_max * composition_sum
            )
            # Renormalize to maintain sum-to-one constraint
            mutants[j, :20] = mutants[j, :20] / np.sum(mutants[j, :20])
    
    return mutants
#end vector_mutation


# =============================================================================
# EVOLUTION MODEL CLASS
# =============================================================================

class EvolutionModel:
    """
    Main class for genetic algorithm optimization of glass compositions.
    
    Handles data loading, neural network models, property prediction,
    fitness evaluation, and evolutionary operations.
    """
    
    def __init__(self):
        """Initialize empty model - call load() to populate with data and models."""
        # Glass property datasets
        self.db_density = None
        self.db_youngs_modulus = None
        self.db_glass_transition = None
        self.db_melting_temp = None
        self.db_liquidus_temp = None
        self.dissociation_data = None
        
        # Neural network models
        self.nn_molar_volume = None
        self.nn_youngs_modulus = None
        self.nn_glass_transition = None
        self.nn_melting_temp = None
        self.nn_liquidus_temp = None
        
        # Composition constraints
        self.x_min = None
        self.x_max = None
        self.penalty_min_normalized = None
        self.penalty_max_normalized = None
        
        # Genetic algorithm functions (set after initialization)
        self.crossover = None
        self.mutation = None
        self.population_selection = None
    #end __init__
    
    def load(self):
        """
        Load all datasets and neural network models required for optimization.
        
        Raises:
            FileNotFoundError: If required data files are missing
            Exception: If model loading fails
        """
        try:
            print("Loading glass property datasets and neural network models...")
            
            # Load density dataset and molar volume model
            self._load_density_model()
            
            # Load Young's modulus dataset and model
            self._load_youngs_modulus_model()
            
            # Load glass transition temperature dataset and model
            self._load_glass_transition_model()
            
            # Load melting temperature dataset and model
            self._load_melting_temp_model()
            
            # Load liquidus temperature dataset and model  
            self._load_liquidus_temp_model()
            
            # Initialize constraints
            self.x_min = np.zeros(self.db_density.noxide)
            self.x_max = np.ones(self.db_density.noxide)
            
            # Set genetic algorithm functions
            self.population_selection = default_population_selection
            # Crossover options: default_crossover (domain-informed) or blx_alpha_crossover (random blend)
            self.crossover = blx_alpha_crossover  # Currently using BLX-alpha crossover
            self.mutation = default_mutation
            
            # Normalize penalty bounds
            self.penalty_min_normalized = self.normalize_properties(PENALTY_MIN)
            self.penalty_max_normalized = self.normalize_properties(PENALTY_MAX)
            
            print("✓ All datasets and models loaded successfully")
            
        except Exception as e:
            print(f"Error loading data/models: {e}")
            raise
    #end load
    
    def _load_density_model(self):
        """Load density dataset and molar volume neural network model."""
        print("  Loading density dataset...")
        self.db_density = GlassData('DataBase/rho20oxides.csv')
        self.db_density.info()
        self.db_density.bounds()
        
        # Transform density to molar volume
        self.db_density.oxidemolarmass()
        self.db_density.molarmass()
        self.db_density.y = self.db_density.MolarM / self.db_density.y
        self.db_density.normalize_y()
        
        # Load molar volume neural network
        print("  Loading molar volume neural network...")
        architecture = [20,20,20]
        self.nn_molar_volume = NeuralNetwork(self.db_density.noxide, architecture, 'gelu', 'linear')
        self.nn_molar_volume.compile(3e-4)
        self.nn_molar_volume.ArchName(architecture)
        model_path = f'Models/nnmolarvol{self.nn_molar_volume.namearch}'
        self.nn_molar_volume.load(model_path,True)
        self.nn_molar_volume.info()
    
    def _load_youngs_modulus_model(self):
        """Load Young's modulus dataset and E/G neural network model.""" 
        print("  Loading Young's modulus dataset...")
        self.db_youngs_modulus = GlassData('DataBase/E20oxides.csv')
        self.db_youngs_modulus.info()
        self.db_youngs_modulus.bounds()
        
        # Load dissociation energy data for G calculation
        print("  Loading dissociation energy data...")
        self.dissociation_data = pd.read_csv('dissociationenergy.csv')
        
        # Calculate G values and transform E to E/(2G)
        G = np.zeros(self.db_youngs_modulus.nsample)
        for i in range(self.db_youngs_modulus.nsample):
            G[i] = np.sum(self.dissociation_data['G'].values * self.db_youngs_modulus.x[i, :])
        
        self.db_youngs_modulus.y = self.db_youngs_modulus.y/(2.*G)
        self.db_youngs_modulus.normalize_y()
        
        # Load E/G neural network
        print("  Loading Young's modulus neural network...")
        architecture = [20,20,20]
        self.nn_youngs_modulus = NeuralNetwork(self.db_youngs_modulus.noxide, architecture, 'gelu', 'linear')
        self.nn_youngs_modulus.compile(1e-4)
        self.nn_youngs_modulus.ArchName(architecture)
        model_path = f'Models/nnEsG{self.nn_youngs_modulus.namearch}'
        self.nn_youngs_modulus.load(model_path,True)
        self.nn_youngs_modulus.info()
    
    def _load_glass_transition_model(self):
        """Load glass transition temperature dataset and neural network model."""
        print("  Loading glass transition temperature dataset...")
        self.db_glass_transition = GlassData('DataBase/Tannealing20oxides.csv')
        self.db_glass_transition.bounds()
        self.db_glass_transition.normalize_y()
        
        # Load glass transition temperature neural network
        print("  Loading glass transition temperature neural network...")
        architecture = [20,20,20]
        self.nn_glass_transition = NeuralNetwork(self.db_glass_transition.noxide, architecture, 'gelu', 'linear')
        self.nn_glass_transition.compile(3e-4)
        self.nn_glass_transition.ArchName(architecture)
        self.nn_glass_transition.info()
        model_path = f'Models/nn{self.db_glass_transition.nameproperty}{self.nn_glass_transition.namearch}'
        self.nn_glass_transition.load(model_path,True)
    
    def _load_melting_temp_model(self):
        """Load melting temperature dataset and neural network model."""
        print("  Loading melting temperature dataset...")
        self.db_melting_temp = GlassData('DataBase/Tmelt19oxides.csv')
        self.db_melting_temp.info()
        self.db_melting_temp.bounds()
        self.db_melting_temp.normalize_y()
        
        # Load melting temperature neural network
        print("  Loading melting temperature neural network...")
        architecture = [20,20,20]
        self.nn_melting_temp = NeuralNetwork(self.db_melting_temp.noxide, architecture, 'gelu', 'linear')
        self.nn_melting_temp.compile(3e-4)
        self.nn_melting_temp.ArchName(architecture)
        model_path = f'Models/nn{self.db_melting_temp.nameproperty}{self.nn_melting_temp.namearch}'
        self.nn_melting_temp.load(model_path,True)
        self.nn_melting_temp.info()
    
    def _load_liquidus_temp_model(self):
        """Load liquidus temperature dataset and neural network model."""
        print("  Loading liquidus temperature dataset...")
        self.db_liquidus_temp = GlassData('DataBase/Tsoft20oxides.csv')
        self.db_liquidus_temp.info()
        self.db_liquidus_temp.bounds()
        self.db_liquidus_temp.normalize_y()
        
        # Load liquidus temperature neural network
        print("  Loading liquidus temperature neural network...")
        architecture = [32,32,32,32]
        self.nn_liquidus_temp = NeuralNetwork(self.db_liquidus_temp.noxide, architecture, 'relu', 'linear')
        self.nn_liquidus_temp.compile(3e-4)
        self.nn_liquidus_temp.ArchName(architecture)
        model_path = 'Models/nnTsoft3c20.h5'  # Hardcoded path as in original
        self.nn_liquidus_temp.load(model_path)
        self.nn_liquidus_temp.info()
    
    def calculate_properties(self, compositions):
        """
        Calculate glass properties from compositions using neural network models.
        
        Args:
            compositions (np.ndarray): Glass compositions to evaluate
            
        Returns:
            np.ndarray: Array with columns [density, youngs_modulus, glass_transition_temp, melting_temp]
        """
        # Calculate density via molar volume prediction
        density = self.db_density.GlassDensity(self.nn_molar_volume, self.db_density.oxide, compositions)
        
        # Calculate Young's modulus via E/G prediction
        youngs_modulus = self.db_youngs_modulus.YoungModulus(
            self.nn_youngs_modulus, self.dissociation_data, self.db_youngs_modulus.oxide, compositions
        )
        
        # Calculate glass transition temperature
        glass_transition_pred = self.nn_glass_transition.model.predict(compositions).transpose()[0, :]
        glass_transition_temp = self.db_glass_transition.physicaly(glass_transition_pred)
        
        # Calculate melting temperature (uses 19 oxides, drop last column)
        melting_temp_pred = self.nn_melting_temp.model.predict(compositions[:, :-1]).transpose()[0, :]
        melting_temp = self.db_melting_temp.physicaly(melting_temp_pred)
        
        return np.vstack((density, youngs_modulus, glass_transition_temp, melting_temp)).transpose()
    
    def normalize_properties(self, properties):
        """
        Normalize properties to [0,1] range based on realistic physical ranges.
        
        The datasets use Z-score normalization, but for fitness calculation we need
        min-max normalization with physically meaningful ranges.
        
        Args:
            properties (np.ndarray): Raw property values in physical units
            
        Returns:
            np.ndarray: Normalized properties in [0,1] range
        """
        # Define realistic physical property ranges for glass materials
        # Based on typical glass property databases and literature
        prop_min = np.array([
            1500.0,    # Density: 1500 kg/m³ (light glasses)
            20.0,      # Young's modulus: 20 GPa (soft glasses) 
            400.0,     # Glass transition: 400 K (low-Tg glasses)
            800.0      # Melting temperature: 800 K (low-melting glasses)
        ])
        prop_max = np.array([
            4500.0,    # Density: 4500 kg/m³ (heavy lead glasses)
            120.0,     # Young's modulus: 120 GPa (stiff glasses)
            1000.0,    # Glass transition: 1000 K (high-Tg glasses)  
            1800.0     # Melting temperature: 1800 K (refractory glasses)
        ])
        
        # Normalize to [0,1] with clipping for out-of-range values
        normalized = (properties - prop_min) / (prop_max - prop_min)
        
        # Clip to [0,1] range to handle any out-of-bounds predictions
        normalized = np.clip(normalized, 0.0, 1.0)
        
        return normalized

    def calculate_fitness(self, normalized_properties):
        """
        Calcule la fitness avec des pénalités progressives (Soft Constraints).
        """
        # 1. Calcul du score de base (optimisation des propriétés)
        base_score = 0.0
        normalized_properties = np.clip(normalized_properties, 0.0, 1.0)
        
        for i in range(len(PROPERTY_WEIGHTS)):
            weight = PROPERTY_WEIGHTS[i]
            if weight > 0:
                if MINIMIZE_PROPERTIES[i]:
                    contribution = (1.0 - normalized_properties[i]) * weight
                else:
                    contribution = normalized_properties[i] * weight
                base_score += contribution

        # 2. Application des Pénalités (Soft Constraints)
        penalty_factor = 1.0
        
        if self.penalty_min_normalized is not None and self.penalty_max_normalized is not None:
            # On vérifie chaque propriété
            for i in range(len(normalized_properties)):
                violation = 0.0
                val = normalized_properties[i]
                min_bound = self.penalty_min_normalized[i]
                max_bound = self.penalty_max_normalized[i]
                
                # Si en dessous du min
                if val < min_bound:
                    violation = min_bound - val
                # Si au dessus du max
                elif val > max_bound:
                    violation = val - max_bound
                if violation > 0:
                    penalty_factor *= np.exp(-10.0 * violation) 

        final_fitness = base_score * penalty_factor
        return final_fitness

    def calculate_fitness_population(self, normalized_properties):
        """Apply fitness calculation to entire population."""
        return np.apply_along_axis(self.calculate_fitness, 1, normalized_properties)

    def evaluate_population(self, compositions):
        """
        Calculate properties and fitness for a population of compositions.
        
        Args:
            compositions (np.ndarray): Population compositions
            
        Returns:
            np.ndarray: Sorted population with [compositions | properties | fitness]
        """
        properties = self.calculate_properties(compositions)
        normalized_properties = self.normalize_properties(properties)
        fitness_scores = self.calculate_fitness_population(normalized_properties)
        
        # Combine all information and sort by fitness (descending)
        population_info = np.column_stack((compositions, properties, fitness_scores))
        sorted_population = population_info[population_info[:, -1].argsort()][::-1]
        
        return sorted_population

    def update_population_properties(self, generation):
        """Recalculate properties and fitness for existing population."""
        return self.evaluate_population(generation[:, :20])  # First 20 columns are compositions

    def create_random_population(self, size):
        """
        Generate random population within composition constraints.
        
        Args:
            size (int): Number of individuals to generate
            
        Returns:
            np.ndarray: Random population with evaluated properties and fitness
        """
        compositions, _ = self.db_density.better_random_composition(size, self.x_min, self.x_max)
        return self.evaluate_population(compositions)

    def evolve_generation(self, current_generation):
        """
        Create next generation through selection, reproduction, and immigration.
        
        Args:
            current_generation (np.ndarray): Current generation sorted by fitness
            
        Returns:
            np.ndarray: New generation sorted by fitness
        """
        # Selection phase
        survivors, dads, moms = self.population_selection(current_generation)
        
        # Reproduction phase
        children = self.mutation(self.crossover(dads, moms), self.x_min, self.x_max)
        
        # Immigration phase (fill remaining slots with random individuals)
        num_immigrants = N_POPULATION - (len(survivors) + len(children))
        immigrants = self.create_random_population(num_immigrants)
        
        # Combine all groups
        new_generation = np.vstack((survivors, children, immigrants))
        
        # Evaluate and sort new generation
        return self.update_population_properties(new_generation)

    def run_evolution(self, initial_generation, num_generations):
        """
        Run genetic algorithm and track fitness history.
        Returns: (final_population, history_df)
        """
        current_generation = initial_generation
        history = [] # Liste pour stocker les données
        
        print(f"Running evolution for {num_generations} generations...")
        for generation in range(num_generations):
            current_generation = self.evolve_generation(current_generation)
            
            # Récupération des stats
            best_fitness = current_generation[0, -1]
            mean_fitness = np.mean(current_generation[:, -1])
            
            # Stockage
            history.append({
                'generation': generation + 1,
                'best_fitness': best_fitness,
                'mean_fitness': mean_fitness
            })
            
            # Progress reporting (toutes les 10 gen pour ne pas spammer)
            if (generation + 1) % 10 == 0:
                print(f"  Generation {generation + 1}/{num_generations}: Best = {best_fitness:.4f} | Mean = {mean_fitness:.4f}")
        
        # Conversion en DataFrame Pandas pour faciliter le traçage
        history_df = pd.DataFrame(history)
        
        return current_generation, history_df

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def calculate_material_constraints(evolution_model, available_materials):
    """
    Calculate maximum composition constraints based on available materials.
    
    Args:
        evolution_model (EvolutionModel): Loaded evolution model
        available_materials (list): List of available oxide names
        
    Returns:
        np.ndarray: Maximum composition constraints per oxide
    """
    # Gather max constraints from all property datasets
    constraint_arrays = [
        evolution_model.db_density.xmax,
        evolution_model.db_youngs_modulus.xmax, 
        evolution_model.db_glass_transition.xmax,
        np.append(evolution_model.db_melting_temp.xmax, 1.0),  # Pad to match length
        evolution_model.db_liquidus_temp.xmax
    ]
    
    constraint_matrix = np.array(constraint_arrays)
    x_max = np.zeros(evolution_model.db_density.noxide)
    
    # Set constraints only for available materials
    for i in range(evolution_model.db_density.noxide):
        if evolution_model.db_density.oxide[i] in available_materials:
            x_max[i] = np.min(constraint_matrix[:, i])
    
    return x_max


def print_top_compositions(results_df, available_materials, n=10):
    """Print the top N glass compositions in a formatted table."""
    
    print("\n" + "=" * 120)
    print(f"TOP {n} OPTIMIZED GLASS COMPOSITIONS")
    print("=" * 120)
    print(f"Available materials: {', '.join(available_materials)}")
    
    # Get the top compositions
    top_df = results_df.head(n).copy()
    
    # Use available materials as the oxide columns to check
    oxide_columns = available_materials
    property_cols = ['density', 'youngs_modulus', 'glass_transition_temp', 'melting_temp', 'fitness']
    
    # Convert compositions to percentages for display
    for col in oxide_columns:
        if col in top_df.columns:
            top_df[col] = (top_df[col] * 100).round(1)
    
    # Round properties for display
    top_df['density'] = top_df['density'].round(1)
    top_df['youngs_modulus'] = top_df['youngs_modulus'].round(1) 
    top_df['glass_transition_temp'] = top_df['glass_transition_temp'].round(1)
    top_df['melting_temp'] = top_df['melting_temp'].round(1)
    top_df['fitness'] = top_df['fitness'].round(4)
    
    # Print main composition components (>0.1% average to show all meaningful components)
    significant_oxides = []
    for col in oxide_columns:
        if col in top_df.columns and top_df[col].mean() > 0.1:
            significant_oxides.append(col)
    
    # Determine column widths based on oxide names and data
    col_widths = {}
    for oxide in significant_oxides:
        # Width should accommodate oxide name and data (XX.X format)
        col_widths[oxide] = max(len(oxide), 6)  # Minimum 6 for "XX.X " format
    
    # Calculate total table width
    rank_width = 4
    fitness_width = 8
    total_width = rank_width + sum(col_widths.values()) + len(significant_oxides) + fitness_width + 2
    
    print("\nMAJOR COMPOSITION COMPONENTS (molar %)")
    print("-" * total_width)
    
    # Build dynamic header
    header = f"{'Rank':<{rank_width}} "
    for oxide in significant_oxides:
        header += f"{oxide:<{col_widths[oxide]}} "
    header += f"{'Fitness':<{fitness_width}}"
    print(header)
    print("-" * total_width)
    
    # Print data rows
    for i, row in top_df.iterrows():
        rank = i + 1
        line = f"{rank:<{rank_width}} "
        for oxide in significant_oxides:
            line += f"{row.get(oxide, 0.0):<{col_widths[oxide]}.1f} "
        line += f"{row['fitness']:<{fitness_width}.4f}"
        print(line)
    
    print("\nPROPERTIES")
    print("-" * 80)
    print(f"{'Rank':<4} {'Density':<8} {'Youngs':<8} {'Tg':<7} {'Tmelt':<8} {'Fitness':<8}")
    print(f"{'    ':<4} {'(kg/m³)':<8} {'(GPa)':<8} {'(K)':<7} {'(K)':<8} {'Score':<8}")
    print("-" * 80)
    
    for i, row in top_df.iterrows():
        rank = i + 1
        print(f"{rank:<4} {row['density']:<8.1f} {row['youngs_modulus']:<8.1f} {row['glass_transition_temp']:<7.1f} "
              f"{row['melting_temp']:<8.1f} {row['fitness']:<8.4f}")
    
    # Summary statistics
    print("\nSUMMARY STATISTICS")
    print("-" * 50)
    print(f"Best fitness score: {top_df['fitness'].max():.4f}")
    print(f"Average fitness (top {n}): {top_df['fitness'].mean():.4f}")
    print(f"Fitness improvement potential: {(1.0 - top_df['fitness'].max())*100:.1f}%")
    
    # Composition analysis - show all available materials
    print(f"\nCOMPOSITION TRENDS (Top {n} Average) - Available Materials")
    print("-" * 60)
    for col in oxide_columns:
        if col in top_df.columns:
            avg_val = top_df[col].mean()
            if avg_val > 0.1:  # Show components with >0.1% (more inclusive)
                print(f"{col:<12}: {avg_val:>6.1f}% ± {top_df[col].std():>4.1f}%")
            elif avg_val > 0.01:  # Show trace components differently
                print(f"{col:<12}: {avg_val:>6.2f}% (trace)")
            else:
                print(f"{col:<12}: {avg_val:>6.3f}% (minimal)")
    
    print(f"\nPROPERTY RANGES (Top {n})")
    print("-" * 50)
    print(f"{'Property':<20} {'Min':<10} {'Max':<10} {'Average':<10}")
    print("-" * 50)
    print(f"{'Density (kg/m³)':<20} {top_df['density'].min():<10.1f} {top_df['density'].max():<10.1f} {top_df['density'].mean():<10.1f}")
    print(f"{'Youngs Mod (GPa)':<20} {top_df['youngs_modulus'].min():<10.1f} {top_df['youngs_modulus'].max():<10.1f} {top_df['youngs_modulus'].mean():<10.1f}")
    print(f"{'Tg (K)':<20} {top_df['glass_transition_temp'].min():<10.1f} {top_df['glass_transition_temp'].max():<10.1f} {top_df['glass_transition_temp'].mean():<10.1f}")
    print(f"{'Tmelt (K)':<20} {top_df['melting_temp'].min():<10.1f} {top_df['melting_temp'].max():<10.1f} {top_df['melting_temp'].mean():<10.1f}")
    
    print("\n" + "=" * 120)
    print(f"✓ Displayed top {len(top_df)} glass compositions from genetic algorithm optimization")
    print("=" * 120)


def setup_logging():
    """Configure logging for the optimization process."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('glass_optimization.log'),
            logging.StreamHandler()
        ]
    )

def plot_fitness_history(history_df, filename='fitness_convergence.png'):
    """
    Plots the evolution of fitness scores over generations.
    """
    plt.figure(figsize=(10, 6))
    
    # ... (Le code de traçage reste le même) ...
    plt.plot(history_df['generation'], history_df['best_fitness'], label='Best Fitness', color='blue')
    plt.plot(history_df['generation'], history_df['mean_fitness'], label='Average Fitness', color='orange', linestyle='--')
    
    plt.title('Convergence of Genetic Algorithm')
    plt.xlabel('Generation')
    plt.ylabel('Fitness Score')
    plt.grid(True)
    plt.legend()
    
    # 1. On sauvegarde quand même une copie (c'est toujours utile)
    # IMPORTANT : Toujours faire savefig AVANT show
    plt.savefig(filename, dpi=300)
    print(f"  ✓ Convergence plot saved to '{filename}'")
    
    # 2. On affiche la fenêtre à l'écran
    print("  ✓ Displaying plot window... (Close window to finish script)")
    plt.show()
# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution function for glass composition optimization."""
    
    print("=" * 60)
    print("GLASS COMPOSITION GENETIC ALGORITHM OPTIMIZATION")
    print("=" * 60)
    print(f"Population size: {N_POPULATION}")
    print(f"Generations: {N_GENERATIONS}")
    print(f"Available materials: {AVAILABLE_MATERIALS}")
    print()
    
    # Initialize and load evolution model
    print("1. Initializing evolution model...")
    evolution_model = EvolutionModel()
    evolution_model.load()
    
    # Set mutation strategy to advanced vector-based mutation
    evolution_model.mutation = vector_mutation
    print("✓ Using advanced vector-based mutation")
    
    # Calculate material constraints
    print("\n2. Setting up composition constraints...")
    x_max = calculate_material_constraints(evolution_model, AVAILABLE_MATERIALS)
    
    # Set base constraints
    x_min = np.zeros(evolution_model.db_density.noxide)
    oxide_names = list(evolution_model.db_density.oxide)
    
    # Apply composition constraints (using global COMPOSITION_CONSTRAINTS)
    for oxide, constraints in COMPOSITION_CONSTRAINTS.items():
        if oxide in oxide_names:
            oxide_idx = oxide_names.index(oxide)
            
            # Apply minimum constraint
            if constraints.get('min') is not None:
                x_min[oxide_idx] = constraints['min']
                print(f"  ✓ {oxide} minimum: {constraints['min']*100:.1f}%")
            
            # Apply maximum constraint  
            if constraints.get('max') is not None:
                x_max[oxide_idx] = min(x_max[oxide_idx], constraints['max'])
                print(f"  ✓ {oxide} maximum: {constraints['max']*100:.1f}%")
    
    # Apply constraints to model
    evolution_model.x_min = x_min
    evolution_model.x_max = x_max
    print("  ✓ Composition constraints applied")
    
    # Set property constraints
    print("\n3. Setting up property constraints...")
    print(f"  ✓ Density range: {PENALTY_MIN[0]:.0f} - {PENALTY_MAX[0]:.0f} kg/m³")
    print(f"  ✓ Young's modulus range: {PENALTY_MIN[1]:.0f} - {PENALTY_MAX[1]:.0f} GPa")
    print(f"  ✓ Glass transition temp range: {PENALTY_MIN[2]:.0f} - {PENALTY_MAX[2]:.0f} K")
    print(f"  ✓ Melting temperature range: {PENALTY_MIN[3]:.0f} - {PENALTY_MAX[3]:.0f} K")
    print("  ✓ Property constraints applied")
    
    # Create initial population
    print(f"\n4. Creating initial population of {N_POPULATION} individuals...")
    initial_population = evolution_model.create_random_population(N_POPULATION)
    initial_best_fitness = initial_population[0, -1]
    print(f"  ✓ Initial best fitness: {initial_best_fitness:.4f}")
    
    # Run evolution
    print(f"\n5. Running genetic algorithm evolution...")
    # MODIFICATION ICI : On récupère deux variables maintenant
    final_population, history_df = evolution_model.run_evolution(initial_population, N_GENERATIONS)
    final_best_fitness = final_population[0, -1]
    
    # Save history to CSV (Pour comparer tes versions plus tard !)
    history_df.to_csv('fitness_history.csv', index=False)
    print("  ✓ Fitness history saved to 'fitness_history.csv'")

    # Plot convergence
    plot_fitness_history(history_df)

    # ... (Suite du code existant : Display results summary) ...
    # Display results summary
    print(f"\n6. Evolution complete!")
    print(f"  Initial best fitness: {initial_best_fitness:.4f}")
    print(f"  Final best fitness: {final_best_fitness:.4f}")
    print(f"  Improvement: {final_best_fitness - initial_best_fitness:.4f}")
    
    # Save results
    print(f"\n7. Saving results...")
    oxide_labels = list(evolution_model.db_density.oxide)
    property_labels = ['density', 'youngs_modulus', 'glass_transition_temp', 'melting_temp']
    column_labels = oxide_labels + property_labels + ['fitness']
    
    results_df = pd.DataFrame(final_population, columns=column_labels)
    results_df.to_csv('generation_final.csv', index=False)
    print("  ✓ Results saved to 'generation_final.csv'")
    
    # Display best composition
    print(f"\n8. Best glass composition found:")
    best_individual = final_population[0]
    print("  Composition (oxide fractions):")
    for i, oxide in enumerate(oxide_labels):
        if best_individual[i] > 0.001:  # Only show significant components
            print(f"    {oxide}: {best_individual[i]:.3f} ({best_individual[i]*100:.1f}%)")
    
    print("  Properties:")
    print(f"    Density: {best_individual[PROPERTY_INDICES['density']]:.1f} kg/m³")
    print(f"    Young's modulus: {best_individual[PROPERTY_INDICES['youngs_modulus']]:.1f} GPa") 
    print(f"    Glass transition temp: {best_individual[PROPERTY_INDICES['glass_transition_temp']]:.1f} K")
    print(f"    Melting temperature: {best_individual[PROPERTY_INDICES['melting_temp']]:.1f} K")
    print(f"    Fitness score: {best_individual[PROPERTY_INDICES['fitness']]:.4f}")
    
    # Check if best composition meets all constraints
    print(f"\n9. Constraint validation:")
    best_properties = [
        best_individual[PROPERTY_INDICES['density']],
        best_individual[PROPERTY_INDICES['youngs_modulus']], 
        best_individual[PROPERTY_INDICES['glass_transition_temp']],
        best_individual[PROPERTY_INDICES['melting_temp']]
    ]
    
    constraints_met = True
    for i, (prop_val, min_val, max_val, prop_name) in enumerate(zip(
        best_properties, PENALTY_MIN, PENALTY_MAX, 
        ['Density', 'Young\'s modulus', 'Glass transition temp', 'Melting temp'])):
        
        if min_val <= prop_val <= max_val:
            print(f"  ✓ {prop_name}: {prop_val:.1f} (within bounds)")
        else:
            print(f"  ✗ {prop_name}: {prop_val:.1f} (outside bounds [{min_val:.1f}, {max_val:.1f}])")
            constraints_met = False
    
    if constraints_met:
        print("  ✓ All property constraints satisfied!")
    else:
        print("  ⚠ Some property constraints not satisfied. Consider adjusting bounds or weights.")
    
    # Display top compositions table
    print_top_compositions(results_df, AVAILABLE_MATERIALS, n=10)
    
    print(f"\n11. Optimization complete! Check 'generation_final.csv' for all results.")
    
    return results_df


if __name__ == "__main__":
    try:
        results = main()
        print("\n✓ Glass optimization completed successfully!")
        
    except Exception as e:
        print(f"\n✗ Error during optimization: {e}")
        logging.error(f"Optimization failed: {e}", exc_info=True)
        raise