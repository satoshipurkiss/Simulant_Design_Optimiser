# Sim_Optim Documentation

## Overview

This repository contains two main components:

- **Sim_Optimiser.ipynb**: A Jupyter notebook for running and experimenting with optimisation tasks.
- **Sim_Optim.py**: A Python module implementing the core optimisation logic.

---

## Sim_Optimiser.ipynb

### Purpose

The notebook provides an interactive environment to:

- Load datasets.
- Configure optimisation parameters.
- Run optimisation routines using `Sim_Optim.py`.
- Visualise and analyse results.

## Default dataset
The default oxide geochemistry dataset provided was collected by one person (Satoshi Purkiss) over the course of about a month.
It details the oxide geochemistry of all available feedstocks and simulants with the Vulcan Analogue Sample Facility.

The default MidIR spectroscopy dataset is currently incomplete, but represents some of the feedstocks in the Vulcan Facility.

The Vulcan Facility is a geological repository and analytical laboratory focused on the research, curation, and characterisation of analogue samples.
For further information on the Vulcan Facility, please contact May Martin at May.Martin@ext.esa.int, or go to https://vulcan.esa.int/

### How to Use

1. **Setup**
    - Ensure you have Python 3.8+ installed.
    - Install required packages:
      ```
      pip install -r requirements.txt
      or
      conda env create --name Sim_Optim -f environments.yml
      ```
    - Place your feedstock library (e.g., Excel or CSV file) in the project directory.
    - Place the desired geochemistry of the simulant(s) (e.g., Excel or CSV file) in the project directory.

    For more information on setup look at the README file in the main directory.

2. **Open the Notebook**
    - Launch Jupyter Notebook:
      ```
      jupyter notebook
      ```
    - Open `optimiser.ipynb`.

3. **Configure Parameters**
    - In the notebook, specify:
      - Input dataset paths.
      - Ensure datasets to fit structure:
        - Name of feedstock/simulant as index
        - The rest of the columns must be oxide geochemistry, with the format "oxide_Wt%" (e.g. SiO2_Wt%)


      - Configure variables to use-case:
      
      *data_input*
        Tells the program which data type you are analysing, to ensure that the correct plot is produced
        Ensure you pick either:
          "Oxides" or "Spectra"

      *oxides_to_include*
        - Identifies specific oxides to use in the optimiser. 
        - If you would like to use all available oxides, set as None.
        - Constraining your oxides may result in a less accurate simulant.
        - E.g. if you would like to only assess SiO2, Cao, and FeO-T:
            oxides_to_include = ["SiO2_Wt%", "CaO_Wt%", "FeO-T_Wt%"]

      *simulants_to_assess*
        - Identifies which simulants you would like to optimise for
        - Useful if you have a amount of desired simulant geochemitry, but only want to evaluate a small number of simulants at a given time.
        - If you would like to evaluate all available simulants, set as None.
        - E.g. if you would like to assess simulants for Amundsen and Shackleton only:
            simulants_to_assess = ["Amundsen", "Shackleton"]

      *K_max*
        - Sets the maximum number of feedstocks that the optimiser will assess up to.
        - Constraining the maximum number of feedstocks may result in a less accurate simulant.
        - Simulants will typically use 3-5 feedstocks for practicality.

      *feedstock_cols*
        - Identifies specific feedstocks to use in the optimiser.
        - If you would like to use all available feedstocks, set as None.
        - Constraining your feedstock options may result in a less accurate simulant.
        - E.g. if you would like to only assess Bronzite Powder, Olivine Powder, and LHS-1:
            feedstock_cols = ["Bronzite_Powder", "Olivine_Powder", "LHS-1"]

        - This approach is useful when you want to:
            # Test specific combinations of materials
            # Exclude certain feedstocks due to availability constraints
            # Focus on a subset of materials for computational efficiency
            # Compare performance with different material combinations

      *solvers*
        - Identifies which solver(s) to use in the optimiser.
        - Multiple solvers can be used for comparison.
        - Each solver has different properties:

            scipy-slsqp
              # SciPy's Sequential Least SQuares Programming
              # - Fastest execution time
              # - Good for initial exploration
              # - May not find global optimum

            cvxpy-continuous 
              # CVXPY's continuous variable solver
              # - Most accurate results
              # - Better constraint handling
              # - Relatively slower but more reliable
              # - Recommended for final results
                          
            pure
              # Pure Python implementation
              # - No external dependencies beyond NumPy/Pandas
              # - Educational/debugging purposes
              # - Very slow performance
              # - Limited to simple problems

      *verbose*
        - Boolean variable
        - Control flag for detailed output during optimisation
        - When true displays:
            # - Iteration-by-iteration progress
            # - Intermediate solution candidates
            # - Convergence metrics
            # - Constraint satisfaction details

        - Will take slightly longer to run
        - Useful for debugging and understanding algorithm behavior.

      *plot*
        - Boolean variable
        - Control flag for if plot is shown for each simulant evaluated
        - Plot shows:
            # Target vs predicted composition comparison charts
            # Feedstock proportion bar charts
            # Error convergence plots
            # Comparison of feedstocks with change in number of feedstocks

        - Set to False to suppress plots for batch processing.

      *threshold*
        - Control flag for the amount of change an increase in max number of feedstocks.
        - Used to pick the ideal number of feedstocks to reccomend.
        - Smaller values would result in more feedstocks being used, but would increase the accuracy of the optimisation.

      *tol*
        - Defines how close the predicted composition must be to the target before the optimisation is considered successful.
        - Units: weight percentage points (e.g., 1e-2 = 0.01 wt%)
        - Smaller values = more accurate results but longer computation time.

      *w*
        - This would specify the weighting of each component that is used for the optimisation.
        - You do not need to specify all the components being used, just the ones you want to prioritise/reduce focus on.

        *output_dir*
        - Sets the location for any plots or tables generated. 
        - If set to None, plots will not automatically save.

4. **Run Optimisation**
    - Execute the notebook cells sequentially.
    - The notebook will:
      - Load data.
      - Initialise the optimiser.
      - Run the optimisation loop.
      - Display results (tables, plots).

5. **Analyse Results**
    - Use provided visualisations to interpret the optimisation outcomes.
    - Export results if needed.
  
6. **Configure Plots**
    - If you would like to customise the plots generated, there are several cells at the end of the notebook that can easily be modified without changing the backend package.
    - These cells show the same formatting as the output plots.
    - Modifying these cells does not affect the backend package.
    
---

## Sim_Optim.py

### Purpose

This module contains the core logic for optimisation. It is designed to be reusable and modular.

### How It Works

1. **Initialisation**
    - The optimiser is instantiated with:
      - Dataset (molecules, reactions, etc.).
      - Objective function.
      - Algorithm parameters.

2. **Algorithm**
    - Implements an optimisation algorithm (Greedy Orthogonal Matching Pursuit):
      - **Population Generation**: Creates an initial set of candidate solutions.
      - **Evaluation**: Scores each candidate using the objective function.
      - **Selection**: Chooses top candidates for reproduction.
      - **Crossover & Mutation**: Generates new candidates by combining and altering existing ones.
      - **Iteration**: Repeats evaluation and selection for a set number of generations.

3. **Output**
    - Returns the best candidates found.
    - Produces relevant plots.
    - Provides metrics and logs for analysis.