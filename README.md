# Symptom-Based Disease Predictor (Machine Learning)

A clean, browser-ready Machine Learning web application that trains a **Bernoulli Naive Bayes** classifier on a labeled dataset of 280 symptom-condition records across 14 medical conditions and predicts posterior probabilities for user-selected symptoms.

## Project Structure

- `index.html` — Web interface with symptom search, selection tags, model accuracy banner, and probability output
- `style.css` — Clean, responsive stylesheet
- `dataset.csv` — Tabular training dataset (280 labeled records, 54 binary symptom features, 14 disease classes)
- `dataset.js` — Browser-ready representation of `dataset.csv` and clinical guidance metadata
- `naive_bayes.js` — Bernoulli Naive Bayes implementation with Laplace smoothing (`alpha = 1.0`), log-sum-exp posterior normalization, and 80/20 train-test validation
- `script.js` — UI event handling, model training trigger, and prediction rendering
- `train_model.py` — Optional Python script to verify training and evaluation metrics on `dataset.csv`

## How It Works

1. **Feature Representation:** Each patient case is represented as a 54-dimensional binary feature vector $x = (x_1, x_2, \dots, x_{54}) \in \{0, 1\}^{54}$.
2. **Training & Validation:** On startup, the classifier evaluates an 80/20 train-test split (224 training samples, 56 test samples), logs test accuracy in the top status bar, and fits on the full dataset for inference.
3. **Posterior Probability Estimation:** Using Bayes' theorem with Laplace smoothing:
   $$P(C_k \mid x) \propto P(C_k) \prod_{i=1}^{54} P(x_i = 1 \mid C_k)^{x_i} \left(1 - P(x_i = 1 \mid C_k)\right)^{1 - x_i}$$

## Running & Hosting

- **Locally:** Open `index.html` in any browser, or run `python train_model.py` in a terminal to inspect model evaluation metrics.
- **GitHub Pages:** Upload all files in this folder to your GitHub repository root and enable **Settings > Pages** (`main` branch, `/ (root)`).
