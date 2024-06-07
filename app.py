from flask import Flask, render_template, send_file, jsonify
import io
import logging
from live_monitoring import build_graph, last_graph
from model_trainer_CNN_LSTM import fine_tune_model

app = Flask(__name__)

@app.route('/plot.png')
def plot_png():
    img, new_data = build_graph()
    if img:
        return send_file(io.BytesIO(img.getvalue()), mimetype='image/png')
    elif last_graph:
        return send_file(io.BytesIO(last_graph.getvalue()), mimetype='image/png')
    else:
        return "No graph available", 204

@app.route('/status')
def status():
    _, new_data = build_graph()
    return jsonify({"new_data": new_data})

@app.route('/fine_tune', methods=['POST'])
def fine_tune():
    fine_tune_model()
    return jsonify({"status": "Model fine-tuned successfully"})

@app.route('/')
def index():
    return render_template('index.html')

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    app.run(debug=True)
