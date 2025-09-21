# app.py
from flask import Flask, request, jsonify, send_from_directory
import joblib
import os

app = Flask(__name__, static_folder='web')

# Load model & vectorizer (paths relative to project root)
MODEL_PATH = os.path.join('prototype', 'fake_review_model.joblib')
VEC_PATH = os.path.join('prototype', 'tfidf_vectorizer.joblib')

if not os.path.exists(MODEL_PATH) or not os.path.exists(VEC_PATH):
    raise SystemExit("Model or vectorizer not found. Run `python train_model.py` first.")

clf = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)

# Simple keywords for aspect scoring (demo)
ASPECT_KEYWORDS = {
    "quality": ["quality", "fabric", "material", "stitch", "craftsmanship", "premium"],
    "delivery": ["delivery", "shipping", "arrived", "delay", "packaging", "on time", "late"],
    "size": ["size", "fit", "fits", "small", "large", "measurement"],
    "packaging": ["packaging", "box", "sealed", "package", "wrapped"]
}

def compute_aspect_scores(text):
    t = text.lower()
    scores = {}
    for aspect, kws in ASPECT_KEYWORDS.items():
        count = sum(t.count(k) for k in kws)
        scores[aspect] = min(5, 1 + count)  # demo mapping (1-5)
    return scores

@app.route('/predict_review', methods=['POST'])
def predict_review():
    data = request.get_json(force=True)
    review = data.get('review', '')
    if not review:
        return jsonify({"error": "review text required"}), 400
    x = vectorizer.transform([review])
    prob_fake = float(clf.predict_proba(x)[0][1])  # [prob_genuine, prob_fake]
    label = "fake" if prob_fake > 0.5 else "genuine"
    aspects = compute_aspect_scores(review)
    return jsonify({
        "review": review,
        "fake_probability": prob_fake,
        "label": label,
        "aspect_scores": aspects
    })

# Serve the demo page
@app.route('/', methods=['GET'])
def index():
    return send_from_directory('web', 'index.html')

if __name__ == '__main__':
    app.run(port=8787, host='0.0.0.0', debug=True)
