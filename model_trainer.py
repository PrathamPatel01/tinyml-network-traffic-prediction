import numpy as np
from keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential, save_model
from keras.layers import Conv1D, MaxPooling1D, Flatten, RepeatVector, LSTM, Dense
import joblib
import logging
from data_handler import read_data

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

model_file = 'trained_model.h5'
scaler_file = 'scaler.gz'
sequence_length = 5


def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data['Length'].iloc[i:i + seq_length].astype(float)
        print(f"Index {i}: x.shape = {x.shape}")  # Print the shape of x
        y = data['Length'].iloc[i + seq_length].astype(float)
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def create_model():
    model = Sequential([
        Conv1D(filters=64, kernel_size=2, activation='relu', input_shape=(sequence_length, 1)),
        MaxPooling1D(pool_size=2),
        Flatten(),
        RepeatVector(1),
        LSTM(25, activation='relu', return_sequences=True),
        LSTM(25, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.01), loss='mse')  # Experiment with different learning rates

    return model


def train_and_save_model(epochs=100, validation_split=0.2):
    """Trains and saves the model with hyperparameter options.

    Args:
        epochs (int, optional): Number of epochs to train. Defaults to 10.
        validation_split (float, optional): Fraction of data for validation. Defaults to 0.2.
    """

    logging.info("Training model...")
    df = read_data()
    if df.empty:
        logging.error("No data available for training")
        return

    df_resampled = df.resample('10s', on='Timestamp').sum().fillna(0).reset_index()

    scaler = MinMaxScaler()
    df_resampled['Length'] = scaler.fit_transform(df_resampled[['Length']])
    X, y = create_sequences(df_resampled, sequence_length)
    print(X.shape)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = create_model()
    # Early stopping can be implemented here (see comments below)

    history = model.fit(X, y, epochs=epochs, verbose=1, validation_split=validation_split)
    # Plot training and validation loss curves (see comments below)

    save_model(model, model_file)
    joblib.dump(scaler, scaler_file)
    logging.info("Model trained and saved.")


if __name__ == '__main__':
    print("Training model...")
    train_and_save_model()
