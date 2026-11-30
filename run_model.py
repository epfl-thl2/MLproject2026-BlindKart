"""
run_model.py - run the trained model on test data sets or on live footage.


Input (never modified):


Output (in --output-dir, default ./data):
    



Examples:
    python run_model.py --mode test     # run on a test set
"""



# parsing info: do I want to test on test data, or test irl or run irl

import argparse
import numpy as np
import torch
from train_model import OUT_SHAPE, Sample, create_model, customized_loss



def parse_args():
    p = argparse.ArgumentParser(description="run the trained model saved in model_weights.pt")
    p.add_argument(
        "--mode",
        choices=["test", "irl-test", "irl"],
        default="test",
        help=(
            "Run mode: "
            "'test' = evaluate on test set (the test data sets must be in ./data), "
            "'irl-test' = run on IRL camera footage for testing, "
            "'irl' = just run on IRL camera footage."
        ),
    )
    
    return p.parse_args() 



# in main: based on the parsing flag, run the model


def run_test(model, args, device):
    print("running under test flag\n")
    

    



if __name__ == "__main__":
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # loading the trained model
    model = create_model().to(device)
    #state_dict = torch.load("model_weights.pt", map_location=device)
    #model.load_state_dict(state_dict)
    model.eval()    # inference, we dont want to randomly dropout on a forward pass

    # Load testing data
    #x_train = np.load("data/X_test.npy")
    #y_train = np.load("data/y_test.npy")

    if args.mode == "test":
        run_test(model, args, device)
    elif args.mode == "irl-test":
        print("irl testing not implemented yet!\n")
    elif args.mode == "irl":
        print("irl running not implemented yet!\n")

    





