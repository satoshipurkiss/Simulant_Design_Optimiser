# Mineralogy_Identifier
This module establishes a methodology to establish the mineralogy of a given lunar regolith sample, by analysing the MidIR spectrum collected using an apparatus like an FTIR.

The methodology is based on the work done by May Martin for her PhD thesis: 
    "IR Spectroscopy of Planetary Regolith Analogues, Lunar Meteorites, and Apollo Soils"
For more information please contact May at May.Martin@ext.esa.int

This directory contains the following components:
- **fsm2mineralogy.py**
- **Mineralogy_Identifier.ipynb**


# fsm2mineralogy.py
Python file that analyses the fsm data for mineral identification.

For further information on each method, please look at the relevant docstring.
This module has the following methods:

## load_fsm_to_df(fsm_file, verbose)
Converts raw fsm files to a usable Pandas DataFrame format.

## mineralogy_identifier(wavelength, amplitude, SNR_tol, verbose)
Using MidIR spectrum, identifies the likely mineralogy using spectrum band ratios. 
Returns a string identifying the mineral identified, or "Unknown"

## plot_mineralogy_heatmap_basic(fsm_df, SNR_tol, title_suffix)
Using the DataFrame generated in load_fsm_to_df(), creates a flat plot of the mineralogy of the sample. 

## plot_mineralogy_heatmap_interactive(fsm_df, SNR_tol, title_suffix)
Using the DataFrame generated in load_fsm_to_df(), creates a pop up of an interactive plot of the mineralogy of the sample. 
When you click a pixel in the heatmap, the spectrum analysed pops up separately. 


# Mineralogy_Identifier.ipynb
Uses fsm2mineralogy.py but is a user-friendly interface for use by researchers, even if Python proficiecy is low. 

## Loading Data
fsm files should be saved in the directory format of: ../Data/FSM_DATA_DIR/SAMPLE_ID/EXAMPLE.fsm
    Where:
        FSM_DATA_DIR should be a broad sample designation (e.g. Apollo Samples)
        SAMPLE_ID should be a directory containing which samples have been analysed (e.g. 67481,96)
        EXAMPLE.fsm should be the fsm files of the exact analysed samples (e.g. Bulk_6748196_smoothed.fsm)

If you wish to change this folder architecture, you will need to amend the load_fsm_to_df() method in fsm2mineralogy.py, and the last cell in Mineralogy_Identifier.ipynb.

## Plotting one spectrum from fsm
You can plot one spectrum in a given fsm file to ensure you are analysing the correct data

## Plotting mineralogical map of an analysed sample
You can plot the full, interactive mineralogical map of a given sample. 

For more information on this please contact Satoshi Purkiss at satoshipurkiss@gmail.com