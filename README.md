To run the emultator : .\mupen64plus-ui-console.exe --input mupen64plus-input-sdl.dll <ROM_NAME>


Test set generation
--------------------
To create the test set, we use footage taken from a smartphone. test_generator.py take several frame regulary and ask the user to labellize. The labelized images are in test_set_images folder and the scripts creates test_set_labels.csv. 
To run the labelizer for test set: python .\test_generator.py
[A]: left, [W]: straight ahead, [D]: right, [space]: skip, [Q]: leave & register


