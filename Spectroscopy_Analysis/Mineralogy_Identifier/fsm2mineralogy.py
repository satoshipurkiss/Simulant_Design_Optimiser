import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from specio import specread
import matplotlib.patches as mpatches
from collections import Counter


class fsm2mineralogy:
    def __init__(self):
        pass

    def load_fsm_to_df(self, fsm_file, verbose=False):
        """
        Loads FSM (Fourier Spectral Mapping) data from a file and converts it into a pandas DataFrame.
        Parameters
        ----------
        fsm_file : str
            Path to the FSM file to be read.
        verbose : bool, optional
            If True, plots the amplitude curves for the first 1000 amplitudes using matplotlib. Default is False.
        Returns
        -------
        pandas.DataFrame or None
            DataFrame containing the wavelength and amplitude data from the FSM file.
            The DataFrame has one column for 'wavelength' and additional columns for each amplitude
            in the format 'amplitude_i', where i is the amplitude index.
            Returns None if the file cannot be read.
        Raises
        ------
        Prints an error message and returns None if reading the FSM file fails.
        Notes
        -----
        - The FSM file is read using the `specread` function, which should return an object with
          'wavelength' and 'amplitudes' attributes.
        - The method assumes that 'amplitudes' is a 2D array where each row corresponds to an amplitude curve.
        - If `verbose` is True, the method plots the first 1000 amplitude curves with very thin lines.
        """

        try:
            fsm_data = specread(fsm_file)
        except Exception as e:
            print(f"Error reading {fsm_file}: {e}")
            return None
        data = {"wavelength": fsm_data.wavelength}
        for i in range(fsm_data.amplitudes.shape[0]):
            data[f"amplitude_{i}"] = fsm_data.amplitudes[i]
        fsm_df = pd.DataFrame(data)
        if verbose:
            plt.figure(figsize=(12, 8))
            for i in range(1000):
                plt.plot(
                    fsm_df["wavelength"],
                    fsm_df[f"amplitude_{i}"],
                    label=f"amplitude_{i}",
                    linewidth=0.1,
                )
                plt.xlabel("Wavelength")
                plt.ylabel("Amplitude")
                plt.title("Amplitude Curves from DataFrame")
                plt.show()
        return fsm_df

    def mineralogy_identifier(
        self, wavelength, amplitude, SNR_tol=2, verbose=False
    ):
        """
        Identify mineralogy type from spectroscopy data using wavelength and amplitude arrays.

        This method implements a flowchart-based approach to classify minerals by analyzing
        characteristic absorption and reflection features in the provided spectrum. It calculates
        key spectral ratios and positions, compares them against empirical thresholds, and
        returns the identified mineral type.

        Parameters
        ----------
        wavelength : np.ndarray
            Array of wavelength values (in nm) corresponding to the measured spectrum.
        amplitude : np.ndarray
            Array of amplitude (intensity/reflectance) values for each wavelength.
        SNR_tol : float, optional
            Signal-to-noise ratio threshold below which the spectrum is considered too noisy
            for reliable identification. Default is 2.
        verbose : bool, optional
            If True, prints detailed step-by-step information about the identification process.
            Default is False.

        Returns
        -------
        str
            Name of the identified mineral type. Possible values include:
            - "Quartz"
            - "Apatite"
            - "Olivine"
            - "Plagioclase"
            - "Felspathic_Amorphous_Glass"
            - "Mafic_Amorphous_Glass"
            - "Pyroxene"
            - "Unknown" (if identification is not possible or spectrum is too noisy)

        Notes
        -----
        - The method relies on specific wavelength positions and amplitude ratios to distinguish
          between mineral groups (e.g., Olivine, Pyroxene, Quartz, etc.).
        - If the spectrum does not meet the minimum SNR requirement, "Unknown" is returned.
        - The identification logic is based on empirical thresholds and may require calibration
          for different datasets or instruments.
        """

        # Find the position of the deepest absorption (CF) feature (minimum amplitude) between 750 and 1300 nm
        mask = (wavelength >= 1100) & (wavelength <= 1300)
        valid_amplitudes = amplitude[mask]
        CF_pos_amp = np.min(valid_amplitudes)
        CF_pos = wavelength[np.where(amplitude == CF_pos_amp)[0][0]]
        if verbose:
            print(f"CF Position: {CF_pos} nm")

        # Find peak of RB feature (maximum amplitude) between 800 and 1250 nm
        mask = (wavelength >= 800) & (wavelength <= 1250)
        valid_amplitudes = amplitude[mask]
        RB_pos_amp = np.max(valid_amplitudes)

        SNR = RB_pos_amp / CF_pos_amp
        if verbose:
            print(f"SNR: {SNR}")

        if SNR <= SNR_tol:
            if verbose:
                print("Noisy spectrum, cannot accurately identify mineral")
            return "Unknown"

        BR0 = (
            (amplitude[np.where(np.isclose(wavelength, 932))[0]])
            / (amplitude[np.where(np.isclose(wavelength, 1094))[0]])
        )

        #######################################################################
        if BR0 >= 5:
            if verbose:
                print("Mineral is in Olivine + Others Group")
            O_BR1 = (
                (amplitude[np.where(np.isclose(wavelength, 1064))[0]])
                / (amplitude[np.where(np.isclose(wavelength, 932))[0]])
            )
            if O_BR1 >= 2.3:
                if verbose:
                    print("Mineral is Quartz")
                return "Quartz"

            O_BR2 = (
                (amplitude[np.where(np.isclose(wavelength, 940))[0]])
                / (amplitude[np.where(np.isclose(wavelength, 1040))[0]])
            )
            if O_BR2 >= 6.6:
                if verbose:
                    print("Mineral is Apatite")
                return "Apatite"

            O_BR3 = (
                (amplitude[np.where(np.isclose(wavelength, 1036))[0]])
                / (amplitude[np.where(np.isclose(wavelength, 1160))[0]])
            )
            if O_BR3 >= 4.73:
                if verbose:
                    print("Mineral is Olivine")
                return "Olivine"

            O_BR4 = (
                (amplitude[np.where(np.isclose(wavelength, 1150))[0]])
                / (amplitude[np.where(np.isclose(wavelength, 1080))[0]])
            )
            if O_BR4 >= 1:
                if verbose:
                    print("Mineral is Plagioclase")
                return "Plagioclase"

            if CF_pos >= 1210:
                if verbose:
                    print("Mineral is Felspathic Amorphous Glass")
                return "Felspathic_Amorphous_Glass"

            else:
                if verbose:
                    print("Mineral is Mafic Amorphous Glass")
                return "Mafic_Amorphous_Glass"

        #######################################################################
        elif BR0 < 5:
            if verbose:
                print("Mineral is in Pyroxene + Others Group")

            P_BR1_1 = (
                (amplitude[np.where(np.isclose(wavelength, 1064))[0]])
                / (amplitude[np.where(np.isclose(wavelength, 910))[0]])
            )
            P_BR1_2 = (
                (amplitude[np.where(np.isclose(wavelength, 1000))[0]])
                / (amplitude[np.where(np.isclose(wavelength, 960))[0]])
            )
            if P_BR1_1 >= 1 and P_BR1_2 >= 0.9:
                if verbose:
                    print("Mineral is Quartz")
                return "Quartz"

            P_BR2 = (
                (amplitude[np.where(np.isclose(wavelength, 1064))[0]])
                / (amplitude[np.where(np.isclose(wavelength, 932))[0]])
            )
            if P_BR2 > 0.75 and P_BR2 < 2.3:
                if verbose:
                    print("Mineral is Pyroxene")
                return "Pyroxene"

            P_BR3 = (
                (amplitude[np.where(np.isclose(wavelength, 1150))[0]])
                / (amplitude[np.where(np.isclose(wavelength, 1080))[0]])
            )
            if P_BR3 >= 1:
                if verbose:
                    print("Mineral is Plagioclase")
                return "Plagioclase"

            if CF_pos >= 1210:
                if verbose:
                    print("Mineral is Felspathic Amorphous Glass")
                return "Felspathic_Amorphous_Glass"

            else:
                if verbose:
                    print("Mineral is Mafic Amorphous Glass")
                return "Mafic_Amorphous_Glass"

        else:
            if verbose:
                print("Mineral could not be identified")
            return "Unknown"

    def plot_mineralogy_heatmap_basic(
        self, fsm_df, SNR_tol=2, title_suffix=""
    ):
        """
        Generates and displays a heatmap representing the mineralogical composition identified from spectral data.
        This method processes a DataFrame containing spectral measurements, identifies minerals for each spectrum using
        the `mineralogy_identifier` method, and visualizes the results as a color-coded heatmap. Each mineral type is mapped
        to a unique color, and a legend is provided for reference. The method also prints the percentage distribution of each
        mineral type found in the dataset.

        Parameters
        ----------
        fsm_df : pandas.DataFrame
            DataFrame containing spectral data. Must include a 'wavelength' column and multiple 'amplitude_{i}' columns,
            where each column represents the amplitude values for a specific spectrum.
        SNR_tol : float, optional
            Signal-to-noise ratio tolerance used in mineral identification. Default is 2.
        title_suffix : str, optional
            Suffix to append to the heatmap plot title. Default is an empty string.

        Returns
        -------
        mineral_counts_df : pandas.DataFrame
            DataFrame containing the count and percentage of each mineral type identified.

        Notes
        -----
        - The heatmap is constructed by reshaping the identified minerals into a square array.
        - Each mineral type is assigned a distinct color for visualization.
        - The method assumes that the number of spectra (columns minus one) is a perfect square for reshaping.
        - The legend provides a mapping between colors and mineral types.
        - Mineral percentages are calculated and returned for summary statistics.

        Example
        -------
        >>> mineral_counts_df = self.plot_mineralogy_heatmap_basic(fsm_df, SNR_tol=3, title_suffix=" - Sample 1")
        >>> print(mineral_counts_df)
        """
        # Extract amplitude columns
        amplitude_cols = [
            col for col in fsm_df.columns if col.startswith("amplitude_")
        ]
        wavelengths = (
            fsm_df["wavelength"].values
            if "wavelength" in fsm_df.columns
            else fsm_df.index.values
        )

        minerals = []
        for col in amplitude_cols:
            result = self.mineralogy_identifier(
                wavelengths,
                fsm_df[col].values,
                SNR_tol=SNR_tol,
                verbose=False,
            )
            minerals.append(result)

        # Reshape the minerals list into a square array
        side = int(np.sqrt(len(minerals)))
        if side * side != len(minerals):
            raise ValueError(
                "Number of amplitude columns is not a perfect square, cannot reshape to square heatmap."
            )
        mineral_array = np.array(minerals).reshape(side, side)

        # Map each mineral type to a unique integer
        unique_minerals = sorted(set(minerals))
        color_dict = {
            "Felspathic_Amorphous_Glass": "#3B1F2B",
            "Plagioclase": "#E7B10A",
            "Pyroxene": "#0B3954",
            "Quartz": "#BFD7EA",
            "Apatite": "#FF5733",
            "Olivine": "#4CAF50",
            "Mafic_Amorphous_Glass": "#9C27B0",
            "Unknown": "#808080",
        }

        colors = [color_dict[m] for m in unique_minerals]
        # Create a ListedColormap with the explicit colors
        cmap = plt.cm.colors.ListedColormap(colors)
        plt.imshow(heatmap_data, cmap=cmap, interpolation="nearest")
        patches = [
            mpatches.Patch(color=colors[i], label=unique_minerals[i])
            for i in range(len(unique_minerals))
        ]
        plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.title(f"Mineralogy Heatmap{title_suffix}")
        plt.show()

        mineral_counts = Counter(minerals)
        total = len(minerals)
        for mineral, count in mineral_counts.items():
            percentage = (count / total) * 100
            print(f"{mineral}: {percentage:.2f}%")

    def plot_mineralogy_heatmap_interactive(
        self, fsm_df, SNR_tol=2, title_suffix=""
    ):
        # Get the wavelengths array and amplitude columns list.
        if "wavelength" in fsm_df.columns:
            wavelengths = fsm_df["wavelength"].values
            amplitude_cols = [
                col for col in fsm_df.columns if col.startswith("amplitude_")
            ]
        else:
            wavelengths = fsm_df.index.values
            amplitude_cols = sorted(
                fsm_df.columns, key=lambda x: int(x.split("_")[-1])
            )

        minerals = []
        for col in amplitude_cols:
            result = self.mineralogy_identifier(
                wavelengths, fsm_df[col].values, SNR_tol=SNR_tol, verbose=False
            )
            minerals.append(result)

        side = int(np.sqrt(len(minerals)))
        if side * side != len(minerals):
            raise ValueError(
                "Number of amplitude columns is not a perfect square, cannot reshape to square heatmap."
            )
        mineral_array = np.array(minerals).reshape(side, side)

        # Map each mineral type to a unique integer
        unique_minerals = sorted(set(minerals))
        mineral_to_int = {m: i for i, m in enumerate(unique_minerals)}
        heatmap_data = np.vectorize(mineral_to_int.get)(mineral_array)

        # Plot the heatmap with explicit colors for each unique mineral.
        color_dict = {
            "Felspathic_Amorphous_Glass": "#3B1F2B",
            "Plagioclase": "#E7B10A",
            "Pyroxene": "#0B3954",
            "Quartz": "#BFD7EA",
            "Apatite": "#FF5733",
            "Olivine": "#4CAF50",
            "Mafic_Amorphous_Glass": "#9C27B0",
            "Unknown": "#808080",
            "Felspathic_Amphibole": "#8A2BE2",
        }
        colors = [color_dict.get(m, "#ffffff") for m in unique_minerals]
        cmap = plt.cm.colors.ListedColormap(colors)

        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(
            heatmap_data, cmap=cmap, interpolation="nearest", aspect="equal"
        )
        patches = [
            mpatches.Patch(color=colors[i], label=unique_minerals[i])
            for i in range(len(unique_minerals))
        ]
        ax.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.set_title(f"Mineralogy Heatmap{title_suffix}")

        # Define click callback to show the corresponding spectrum in a new popup window
        def onclick(event):
            if (
                event.inaxes == ax
                and event.xdata is not None
                and event.ydata is not None
            ):
                col_pix = int(np.floor(event.xdata + 0.5))
                row_pix = int(np.floor(event.ydata + 0.5))
                if 0 <= row_pix < side and 0 <= col_pix < side:
                    idx = row_pix * side + col_pix
                    if idx < len(amplitude_cols):
                        classification = minerals[idx]
                        spectrum = fsm_df[amplitude_cols[idx]].values
                        # Open a new figure window (popup)
                        fig_spec = plt.figure(figsize=(10, 6))
                        ax_spec = fig_spec.add_subplot(111)
                        ax_spec.plot(
                            wavelengths,
                            spectrum,
                            label=f"{amplitude_cols[idx]} ({classification})",
                        )
                        ax_spec.set_xlabel("Wavelength")
                        ax_spec.set_ylabel("Amplitude")
                        ax_spec.set_title(
                            f"Spectrum for pixel ({row_pix}, {col_pix}) - Classified as {classification}"
                        )
                        ax_spec.legend()
                        fig_spec.show()

        # Keep callback alive
        cid = fig.canvas.mpl_connect("button_press_event", onclick)

        plt.show()

        # Identify mineral percentages
        mineral_counts = Counter(minerals)
        total = len(minerals)

        mineral_counts_df = pd.DataFrame.from_dict(
            mineral_counts, orient="index", columns=["Count"]
        )
        mineral_counts_df["Percentage"] = (
            mineral_counts_df["Count"] / total * 100
        ).round(2)

        return mineral_counts_df

    def bulk_mineralogy_identifier(self, fsm_df, SNR_tol=2, verbose=False):
        minerals = []

        for i in range(len(fsm_df.columns) - 1):
            result = self.mineralogy_identifier(
                fsm_df["wavelength"].values,
                fsm_df[f"amplitude_{i}"].values,
                SNR_tol=SNR_tol,
                verbose=False,
            )
            minerals.append(result)

        mineral_counts = Counter(minerals)
        total = len(minerals)
        mineral_percentages = {
            mineral: (count / total) * 100
            for mineral, count in mineral_counts.items()
        }

        if verbose:
            for mineral, percentage in mineral_percentages.items():
                print(f"{mineral}: {percentage:.2f}%")

        mineral_percentages_df = pd.DataFrame.from_dict(
            mineral_percentages, orient="index", columns=["Percentage"]
        ).round(2)

        return mineral_percentages_df
