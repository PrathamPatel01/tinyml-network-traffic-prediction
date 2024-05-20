from flask import Flask, jsonify, render_template
from threading import Thread
import pandas as pd
import matplotlib.pyplot as plt
import time
import io
import base64

app = Flask(__name__)
data_file = 'packet_data.csv'

def read_data():
    # Read the data from the CSV file and process it
    df = pd.read_csv(data_file, parse_dates=['Timestamp'])
    return df

def create_plot():

    df = read_data()
    # Debugging: Print the columns and first few rows
    print("DataFrame columns:", df.columns)
    print("First few rows of the DataFrame:\n", df.head())

    plt.figure(figsize=(12, 6))
    for ip, group in df.groupby('SourceIP'):
        plt.plot(group['Timestamp'], group['Length'], label=ip)
    plt.xlabel('Time')
    plt.ylabel('Packet Size')
    plt.title('Packet Size Over Time by Source IP')
    plt.legend()
    plt.xticks(rotation=45)
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode('utf8')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/update_graph')
def update_graph():
    graph_url = create_plot()
    return jsonify({'graph': graph_url})

def update_data():
    while True:
        time.sleep(5)
        create_plot()  # This will update the plot every 5 seconds

# Start the background thread
thread = Thread(target=update_data)
thread.daemon = True
thread.start()

if __name__ == '__main__':
    app.run(debug=True)
