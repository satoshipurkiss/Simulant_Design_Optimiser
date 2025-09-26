# Oxide_Chemistry_Analysis

This folder contains scripts and data for analysing oxide chemistry from various geological samples. The main focus is on processing and converting raw oxide data into usable formats for further scientific analysis.

## Folder Structure

- **Oxide_Chemistry_Converter.ipynb**  
  Jupyter notebook for converting and analysing oxide chemistry data.

- **Data/**  
  Contains all raw and processed data files.
  - **Processed_Data/**  
    Pre-processed CSV files for quick access and analysis.
    - `end_members.csv`, `end_members_no_combine.csv`: End member compositions.
    - `Vulcan_raw_weight_pct.csv`, `vulcan_sem_oxide.csv`: Vulcan sample oxide data.
  - **Vulcan_Data/**  
    Raw data from Vulcan and other geological samples, organised by sample and site.
    - Each sample (e.g., `16CY02`, `16GB02`, `Anorthosite_Agglutinate`, etc.) contains subfolders for individual sites.
    - Each site folder typically includes:
      - `Atomic.txt`: Atomic composition data.
      - `Map Sum Spectrum.txt`: Spectrum data.
      - `Oxide.txt`: Oxide composition data.
      ***NOTE***
        This data format was manually created and formatted by copying to clipboard from AztecOne SEM software. Please change methodology if you do not want to do this for each SEM chemistry measurement.

## Usage

1. **Data Preparation:**  
   Place raw data files in the appropriate subfolders under `Data/Vulcan_Data/`.

2. **Data Processing:**  
   Use the `Oxide_Chemistry_Converter.ipynb` notebook to process raw data and generate summary tables or visualisations.

3. **Analysis:**  
   Processed data in `Data/Processed_Data/` can be used for further statistical or chemical analysis.

## Requirements

- Python 3.x
- Jupyter Notebook
- pandas, numpy (for data manipulation)
- matplotlib, seaborn (for plotting, if needed)

## Notes

- Data is organised by sample and site for traceability.
- Processed data files are updated as new analyses are performed.
- For questions or contributions, please contact the repository maintainer.
