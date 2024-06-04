import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential, load_model, save_model
from keras.layers import Conv1D, MaxPooling1D, Flatten, RepeatVector, LSTM, Dense
import joblib
import logging
from data_handler import read_data

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

model_file = 'trained_model.h5'
scaler_file = 'scaler.gz'
sequence_length = 5
some_threshold = 0.01

def create_sequences(data, seq_length):
    xs, ys = [], []
    if len(data) - seq_length <1:
        print("Data is too short for sequence length")

    for i in range(len(data) - seq_length):
        x = data['Length'].iloc[i:i + seq_length].astype(float)
        y = data['Length'].iloc[i + seq_length].astype(float)
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


def preprocess_data(df):
    scaler = MinMaxScaler()
    df['Length'] = scaler.fit_transform(df[['Length']])
    X, y = create_sequences(df, sequence_length)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y, scaler


def fine_tune_model(new_data, epochs=5, validation_split=0.2):
    logging.info("Fine-tuning model...")

    if new_data.empty:
        logging.error("No data available for fine-tuning")
        return

    new_data_resampled = new_data.resample('10s', on='Timestamp').sum().fillna(0).reset_index()
    X_new, y_new, new_scaler = preprocess_data(new_data_resampled)

    try:
        model = load_model(model_file)
        history = model.fit(X_new, y_new, epochs=epochs, verbose=1, validation_split=validation_split)

        val_loss = history.history['val_loss'][-1]
        logging.info(f"Validation loss after fine-tuning: {val_loss}")

        if val_loss < some_threshold:  # Define some threshold for performance comparison
            print("Fine-tuned model saved.")
            save_model(model, model_file)
            joblib.dump(new_scaler, scaler_file)
            logging.info("Fine-tuned model saved.")
        else:
            print("Model did not meet performance criteria.")
            logging.info("Fine-tuned model did not meet performance criteria. Reverting to the old model.")
    except Exception as e:
        logging.error(f"Error during fine-tuning: {e}")
        return


if __name__ == '__main__':
    df_new = read_data()  # Read new data for fine-tuning
    fine_tune_model(df_new)
