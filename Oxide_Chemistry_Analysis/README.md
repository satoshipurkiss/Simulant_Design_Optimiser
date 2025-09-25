# Simulant_Design_Optimiser
Package to help design simulant for extra-planetary exploration

# Package Setup
To get you going, you can simply do the following:
If running Linux and Anaconda is installed:
1) Open the terminal
2) Navigate to the folder this README file is in. 
3) Input the following code: 
    conda env create --name Sim_Optim -f environments.yml

This will create a conda environment called Sim_Optim with all the necessary packages installed.

If you are not running Anaconda on Linux, you can create a virtual environment manually:

1) (https://python.land/virtual-environments/virtualen)
2) Activate the virtual environment
3) Input the following line of code to install the required packages
    pip install -r requirements.txt


# Sim_Optim
This package produces a reccomendation for feedstock design, given a target and input feedstock oxide chemistry or MidIR Spectroscopy.
It requires input of a tabular dataset (excel, csv, txt, etc) in the correct format. 

The correct format can be found in the example dataset which characterises the ESA Vulcan Analogue Sample Facility feedstocks.
    For more information on the ESA Vulcan Facility, please contact May Martin (May.Martin@ext.esa.int).

To produce data in the correct format, this can be done manually, or by using the Oxide_Converter and Spectro_Converter modules.

For further information, please read the relevant README file.


# Oxide_Converter
This module can be used to convert batches of data extracted from a Scanning Electron Microscope (SEM), using the AztecOne software.
Specifically, it converts individual txt files of Element Wt%, and converts this into an average Oxide Wt% for each feedstock.

For further information, please read the relevant README file.

# Spectro_Converter
This module can be used to convert batches of data extracted from a Fourier Transform Infrared (FTIR), using the PerkinElmer software.
Specifically, it converts individual sp files of individual spectra, and converts this into a coadded spectrum for each feedstock.
This measured coadded spectrum is then approximated by a sum of eight gaussian distributions. 

The methodology in which these gaussian distributions should not be changed (e.g. number of gaussians), unless you then analyse all your data similarly. 
In order for the Sim_Optim module to work appropriately, all input feedstocks and simulant targets should be analysed in the same way.

For further information, please read the relevant README file.