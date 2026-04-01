from flask import Flask, request, jsonify
from flask_cors import CORS
from src.classifier import analyze

app = Flask(__name__)
CORS(app)

@app.route('/analyze', methods=['POST'])
def analyze_api():
    data = request.json
    text = data.get("text", "")

    result = analyze(text)

    return jsonify({
        "score": result.credibility_score,
        "classification": result.classification
    })

app.run(debug=True)