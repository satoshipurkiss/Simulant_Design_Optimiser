# Spectroscopy_Comverter
Module to handle raw sp file input, and convert to neat DataFrame for use in Sim_Optim

This directory contains one component:
- **Spectro_Combiner.ipynb**

## Default dataset
By default it will load the ESA Vulcan Analogue Sample Facility FTIR dataset.
This dataset is currently a work in progress.

## Default methodology
The Jupyter notebook first assesses all the folder in the input data directory, and assesses what FTIR data is available.
This is then plotted for each feedstock set, between a wavelength of 750cm^-1 - 1250cm^-1, and between an transmittance of 0-1 (%/100). 
By plotting the extracted data, the user is able to identify which datasets are viable.

Once the samples have been chosen, a sum of Gaussians is used to approximate the given MidIR spectrum.

## Changing the default methodology
The number of Gaussians used to approximate the spectrum is by default 8, but this, and other parameters in the approximation process can be amended.
However, the methodology in which these gaussian distributions should not be changed (e.g. number of gaussians), unless you then analyse all your data similarly. 
In order for the Sim_Optim module to work appropriately, all input feedstocks and simulant targets should be analysed in the same way.

## Data output
Once the Gaussian approximation has been made, a csv file of each feedstock's Gaussian parameters is saved in the directory "Data/Processed_Data/".
The saved parameters are:
    - Amplitude 
    - Mean      
    - Standard Deviation (Std)
    - Half-Width Half-Maximum (HWHM)

This is done for each Gaussian curve used to approximate the given spectrum.

# Note
Currently, the approximation of the MidIR data does a good job at quantifying the recorded data, but it is not a perfect match for the best datasets. 
There is still much room for improvement in this regard, if you are able to improve this please do get in contact with me (satoshipurkiss@gmail.com)