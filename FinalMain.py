import threading
import time
from extend_predictionsV2 import build_graph
from fine_tune_model import fine_tune_model
from data_handler import  read_data



def display_data_loop():
    while True:
        while True:
            time.sleep(5)  # Monitor for 10 seconds
            try:
                thread_build_graph = threading.Thread(target=build_graph)
                thread_build_graph.start()
            except Exception as e:
                print(f"Not Enough Data: {e}")


def fine_tune_model_loop():
    while True:
        while True:
            time.sleep(60)  # Fine-tune model every 60 seconds
            try:
                data = read_data()
                thread_fine_tune_model = threading.Thread(target=fine_tune_model, args=(data,))
                thread_fine_tune_model.start()
            except Exception as e:
                print(f"Error fine-tuning model: {e}")

if __name__ == '__main__':
    print("Starting monitoring...")
    # run capture ad then run this code
    display_data_loop()
    fine_tune_model_loop()

# What will be the output of the following code?

