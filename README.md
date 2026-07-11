# Bicycle Fundamental Diagram (BFD) Method

The BFD method infers fundamental diagrams (density-flow-speed relationships) for bicycle traffic directly from cyclist trajectory data. Adapted from the Platoon Fundamental Diagram (PFD) approach originally developed for motorized vehicles, BFD identifies a neighborhood of interacting cyclists around each "ego" rider, derives local traffic pseudo-states from their relative motion, and aggregates these into density bins to reconstruct complete fundamental diagrams; including the congested branch, which prior bicycle-flow studies have struggled to capture. The method was validated on the BikeZ-ETH-RA mass-cycling experiment and a naturalistic field dataset, and was also used to compare the traffic efficiency of bicycles against cars.

For full methodological details, see the accompanying publication listed below.


## Data Sources
- **BikeZ-ETH-RA Dataset**: Available at Zenodo: https://zenodo.org/records/18098714
- **SRF Dataset**: Available at Zenodo: https://zenodo.org/records/15124431 
- **ARED Dataset**: Available at: http://hdl.handle.net/1803/9358 


## Installation & Run Instructions for Reproduction
1. **System Requirements**:
    - Tested on Windows 11 with Python 3.13 plus the packages listed in `requirements.txt`.
    - No non-standard hardware or specific OS required.
2. **Installation Guide**:
    - Please create a dedicated conda environment (recommended Python 3.11+). To install requirements, please use the package management system pip as follows:
        ```
        pip install -r requirements.txt
        ```
    - Typical install time on a normal desktop computer: ~5 minutes.
    - Please download the relevant data (as specified above), and place them inside the `data/` folder. Then, update the root paths for the data directories in the `src/_constants.py` file; specifically the data classes `CRB_Config` and `SRF_Config`.
3. **Usage Instructions**:
    - To run the BFD method, the main code is
        ```
        src/main_CRB_fd_analysis.py
        ```
    This generates FD plots in `figures/` folder.
    Expected runtime is about ~30 minutes (if neighborhoods are unprocessed).
    - To replicate the comparison across traffic modes (i.e. cars versus bicycles), please run
        ```
        src/figure_3_fd_comparison_cars_ared.py
        src/figure_3_fd_comparison_cars_srf.py
        ```
    This generates cross-mode FD plots in `figures/` folder.
    - To run the BFD method on your own trajectory data, format it to match the structure expected by `src/_constants.py` (see `CRB_Config` for reference), point the config at your data directory, and run `src/main_CRB_fd_analysis.py` as above.


## Publications
```
Quantifying Bicycle Flow Efficiency: Inference of the Fundamental Diagram from Experimental Observations (2026).
El-Baklish, S.K. and Riehl, K. and Ni, Y-C. and Ramseier, T. and Kouvelas, A. and Makridis, M.
(Submitted to Nature Communications)
```
```
BikeZ-ETH – A Mass-Cycling Trajectory Dataset from a Controlled Experiment (2026).
Riehl, K. and El-Baklish, S.K. and Ni, Y-C. and Ramseier, T. and Kouvelas, A. and Makridis, M.
(Accepted in Scientific Data)
```
```
The Fundamental diagram of autonomous vehicles: Traffic state estimation and evidence from vehicle trajectories (2025).
Makridis, M. and El-Baklish, S.K. and Kouvelas, A. and Laval, J.
(Accepted in Communications in Transportation Research)
```
