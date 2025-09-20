
from flask import Flask, jsonify
from model import train_model

app = Flask(__name__)

@app.route('/')
def index():
    model, X_test, y_test = train_model()
    acc = model.score(X_test, y_test)
    return jsonify({"accuracy": acc})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
