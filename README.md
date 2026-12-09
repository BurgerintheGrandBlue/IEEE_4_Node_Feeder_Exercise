# IEEE_4_Node_Feeder_Exercise
GridLABD Version: 5.3.0

Case Names: Z, I, P, ZIP

To reproduce:
Each case is individually set up in the main.glm. Unused cases are commented out.
To run a Z, I, P, or ZIP case simply comment out the other cases using // before each line
To run a test on the transformer do the same but at the bottom of the config file
Then modify each recorder file save location for each household and transformer to:

Load Case: ../outputs/Data/{Case_Type}_Case/{recorder}.csv
replace {Case_Type} with the either Z, I, P, or ZIP
{recorder} is the tailing part of each component indicating what component is collected


Transformer Case: ../outputs/Data/{Transformer size}KVA_Case/{case type}_{recorder}.csv
replace {Transformer size} with the size transformer you are testing
replace {case type} with the either Z, I, P, or ZIP
{recorder} is the tailing part of each component indicating what component is collected

