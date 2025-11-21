# Glass Composition Genetic Algorithm

A Python-based genetic algorithm for optimizing glass compositions using neural network predictions of material properties.

## Overview

This genetic algorithm optimizes glass compositions by finding combinations of oxide components that maximize desired material properties including:
- **Density (ρ)**: Predicted via molar volume neural networks
- **Young's Modulus (E)**: Predicted via E/G ratio neural networks  
- **Glass Transition Temperature (Tg)**: Annealing temperature
- **Melting Temperature (Tmelt)**: Temperature at log(η)=1
- **Softening Temperature (Tsoft)**: Softening point
- **Liquidus Temperature (Tliq)**: Crystallization temperature

## Requirements

```
numpy
pandas
tensorflow
```

Install dependencies:
```bash
pip install numpy pandas tensorflow
```

## File Structure

### Core Files
- **`algo_genetique.py`** - Main genetic algorithm implementation
- **`glassdata.py`** - Glass data loading and processing class
- **`network.py`** - Neural network wrapper for property predictions
- **`display_top_compositions.py`** - Results visualization tool
- **`dissociationenergy.csv`** - Required data for Young's modulus calculations

### Neural Network Models (`Models/`)
Pre-trained neural networks for property prediction:
- `nnmolarvol3c20.h5` - Molar volume (density) prediction
- `nnEsG3c20.h5` - Young's modulus prediction
- `nnTannealing3c20.h5` - Glass transition temperature
- `nnTmelt3c20.h5` - Melting temperature
- `nnTsoft3c20.h5` - Softening temperature
- `nnTliq4c32.h5` - Liquidus temperature

### Training Datasets (`DataBase/`)
Historical glass composition and property data:
- `rho20oxides.csv` - Density training data
- `E20oxides.csv` - Young's modulus training data
- `Tannealing20oxides.csv` - Glass transition temperature data
- `Tmelt19oxides.csv` - Melting temperature data
- `Tsoft20oxides.csv` - Softening temperature data
- `Tliqclean.csv` - Liquidus temperature data

## Usage

### Running the Genetic Algorithm

```bash
python algo_genetique.py
```

The algorithm will:
1. Initialize a population of 1000 random glass compositions
2. Evolve over 10 generations using selection, crossover, and mutation
3. Output the final generation to `generation_final.csv`

### Displaying Results

View the top N compositions with their predicted properties:

```bash
python display_top_compositions.py 10
```

This displays a formatted table with:
- Composition percentages for each oxide
- Predicted density (kg/m³)
- Predicted Young's modulus (GPa)
- Predicted temperatures (K)
- Fitness score [0,1]

## Algorithm Parameters

### Glass Composition
- **20 oxide components**: SiO2, B2O3, Al2O3, MgO, CaO, BaO, Li2O, Na2O, K2O, ZnO, SrO, PbO, Fe2O3, Y2O3, La2O3, TiO2, GeO2, ZrO2, P2O5, V2O5
- **Normalization**: Compositions sum to 1.0 (100%)
- **Constraints**: Minimum 0.01 (1%) per oxide when present

### Genetic Algorithm Settings
- **Population size**: 1000 individuals
- **Generations**: 10
- **Selection**: Tournament selection with elitism
- **Crossover**: Blend crossover (α=0.5)
- **Mutation**: Gaussian mutation (σ=0.01)
- **Elitism rate**: 10% (top 100 individuals preserved)

### Fitness Function
Multi-objective optimization with normalized scoring [0,1]:

```python
fitness = 0.25 * density_score + 0.25 * modulus_score + 0.125 * tg_score + 
          0.125 * tmelt_score + 0.125 * tsoft_score + 0.125 * tliq_score
```

**Target ranges for normalization**:
- Density: 1500-4500 kg/m³
- Young's modulus: 20-120 GPa  
- Glass transition temp: 400-1000 K
- Melting temperature: 1000-2000 K
- Softening temperature: 800-1200 K
- Liquidus temperature: 1000-1800 K

## Output Files

- **`generation_final.csv`** - Final population with compositions, properties, and fitness scores
- Console output showing evolution progress and best individuals per generation

## Technical Details

### Neural Network Architecture
- **Input**: 20 oxide composition percentages
- **Hidden layers**: Varies by property (typically 3 layers, 20 nodes each)
- **Output**: Single predicted property value
- **Training**: Historical glass databases with thousands of samples

### Genetic Operations
- **Selection**: Tournament selection with tournament size = 5
- **Crossover**: Blend crossover ensuring composition constraints
- **Mutation**: Gaussian perturbation with re-normalization
- **Replacement**: Generational with elitism

### Property Predictions
All properties predicted using trained neural networks:
1. **Density**: Via molar volume calculation (MolarMass/MolarVolume)
2. **Young's Modulus**: Via E/G ratio using dissociation energy correlations
3. **Temperatures**: Direct neural network predictions from composition

## Author

**Tony Zaayter**

## License

This project is for research and educational purposes.

## References

Based on neural network models for glass property prediction using oxide composition data.
- `self.penalties_onMax_normalized`

Les fonctions utilisées lors de passage d'une génération à l'autre :

- `self.crossover`
- `self.mutation`
- `self.population_selection`

Elle possède les méthodes suivantes :

<!-- TO DO -->

- `load(self)`  
Charge les bases de données et les modèles ainsi que les fonction de passage de base
- `prop_calculation(self, composition)`  
Renvoie les propriétés de la composition donnée sous la forme d'un tableau où chaque ligne correspond aux valeurs $\rho ,\, E ,\, T_g ,\, T_m$ du verre.
- `normalize(self, prop)`  
Normalise le tableau de propriétés du verre.
- `fitness(self, property_normalized)`  
Renvoie la valeur de fitness pour les propriétés donnés.
- `fitness_func(self, prop_normalized)`  
Renvoie les valeurs de fitness pour le tableau de propriétés donné.
- `init_properties(self, composition)`  
Renvoie la génération correspondant à la population donnée, triée par les valeurs de fitness.
- `update_properties(self, generation)`  
Recalcule les propriétés pour la génération donnée, la trie par les valeurs de fitness et la renvoie.
- `init_generation(self, N)`  
Renvoie une génération aléatoire de la taille donnée.
- `new_generation(self, old_generation)`  
Renvoie la génération suivante.
- `evolution(self, generation, N)`  
Renvoie la génération obtenue après N cycles à partir de la génération donnée.
