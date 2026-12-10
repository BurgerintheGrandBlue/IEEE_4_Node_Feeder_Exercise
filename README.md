# EE530 GridLAB-D Final Project by Patrick Latham and Louis Moench
Software Used:
**GridLABD Version:** 5.3.0. 
**Python (Post-Processing & Plotting):** Python 3 with `numpy`, `pandas`, and `matplotlib`

ZIP Load Cases (Task 2): Z, I, P, ZIP

Transformer Verification Cases (Task 3): 15KVA_Case, 10KVA_Case (tested across Z, I, P, and ZIP)

Reproduction Steps
1. Select the ZIP Load Case
Open glm/main.glm. Each ZIP case is individually set up in the main.glm. Unused cases are commented out.
Uncomment the lines for the case you want to run, and comment out the other three cases by placing // at the start of each line.

2. Select the Transformer Configuration (Task 3 Only)
Open glm/Config.glm and scroll to the PoleTop transformer_configuration blocks at the bottom of the file
Uncomment the transformer rating you want to test (baseline 400 kVA, 15 kVA, or 10 kVA) and comment out the other configurations using //.
3. Update Recorder Save Paths
In glm/main.glm and glm/Household1.glm–Household3.glm, set each recorder's file property to match the active test:
    For task 2: ../outputs/Data/{Case_Type}_Case/{recorder}.csv
        {Case_Type}: Z, I, P, or ZIP

        {recorder}: component-specific suffix (e.g., house_1_load_profile, neighborhood_transformer)
    For task 3:
    ../outputs/Data/{Transformer_Size}KVA_Case/{Case_Type}_{recorder}.csv
    {Transformer_Size}: candidate transformer rating in kVA (e.g., 15, 10)

    {Case_Type}: Z, I, P, or ZIP

    {recorder}: component-specific suffix (e.g., house_1_load_profile, neighborhood_transformer)

4. Running the program
From repo root run 
cd glm
gridlabd main.glm
output files will land in desired test output folders

5. Generating the Graphs:
For each test there is a relevant .py file that will analyze the data and output it into the folder
open the folder that you intend to analyze and in terminal enter:
python {name of python file for analysis}.py
For some cases file save or case assignments will need to be modified, those are at the top of the files 

## Acknowledgments
Thank you to Soham for guidance on Gridlabd syntax and structure  

Python analysis scripts were written with the assistance of Gemini