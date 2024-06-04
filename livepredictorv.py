from keras.models import load_model
import pandas as pd
import numpy as np
from data_handler import read_data
from graph import plot_packet_data
from model_trainer import train_and_save_model
import joblib

model_file = 'trained_model.h5'
scaler_file = 'scaler.gz'
num_predictions = 30  # 30 predictions for 5 minutes ahead at 10s intervals

# Load your trained model
model = load_model('trained_model.h5')
scaler = joblib.load('scaler.gz')

# Define the sequence length
sequence_length = 5


def create_sequences(data, seq_length):
    X = []
    y = []
    for i in range(len(data) - seq_length):
        X.append(data.iloc[i:i + seq_length].tolist())
        y.append(data.iloc[i + seq_length])
    return np.array(X), np.array(y)


def predict(df_resample, X):
    predictions = []
    # Start with the initial sequences from the dataset
    initial_sequence = X[0]  # Start with the first sequence in the dataset

    # Generate predictions for the length of the dataset and additional 5 minutes
    for i in range(len(df_resample) - sequence_length + num_predictions):
        pred = model.predict(initial_sequence.reshape((1, sequence_length, 1)))[0, 0]
        predictions.append(pred)

        new_sequence = np.append(initial_sequence[1:], [pred], axis=0)
        initial_sequence = new_sequence

    print("Predictions (Scaled):")
    print(predictions[:10])
    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1))


if __name__ == '__main__':
    df = pd.read_csv('packet_data.csv', parse_dates=['Timestamp'])
    df.set_index('Timestamp', inplace=True)
    # Step 3: Resample the data to 10-second intervals and sum the packet sizes
    df_resampled = df.resample('10s').sum().fillna(0)
    X, y = create_sequences(df_resampled['Length'], sequence_length)
    prediction_array = predict(df_resampled, X)
    plot_packet_data(prediction_array)
