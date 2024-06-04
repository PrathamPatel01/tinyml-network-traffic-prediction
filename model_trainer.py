import numpy as np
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
    model.compile(optimizer='adam', loss='mse')
    return model


def train_and_save_model():
    logging.info("Training model...")
    df = read_data()
    if df.empty:
        logging.error("No data available for training")
        return

    df_resampled = df.resample('2s', on='Timestamp').sum().fillna(0).reset_index()

    scaler = MinMaxScaler()
    df_resampled['Length'] = scaler.fit_transform(df_resampled[['Length']])
    X, y = create_sequences(df_resampled, sequence_length)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = create_model()
    model.fit(X, y, epochs=10, verbose=1, validation_split=0.2)

    save_model(model, model_file)
    joblib.dump(scaler, scaler_file)
    logging.info("Model trained and saved.")


if __name__ == '__main__':
    print("Training model...")