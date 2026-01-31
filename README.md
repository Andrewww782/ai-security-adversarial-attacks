# Evaluating Adversarial Robustness of CNNs using FGSM Attacks

## Overview
This project investigates the robustness of a Convolutional Neural Network (CNN) against **adversarial attacks**, specifically the **Fast Gradient Sign Method (FGSM)**. Using the MNIST handwritten digit dataset, the project demonstrates how small, human-imperceptible perturbations can drastically degrade model performance.

The goal is to understand **AI security vulnerabilities** and evaluate model behavior under adversarial conditions using reproducible experiments and standard evaluation metrics.

---

## Motivation
Deep learning models often achieve high accuracy on clean data but can be highly vulnerable to adversarial perturbations. In safety-critical and edge AI systems, such vulnerabilities pose serious risks.

This project aims to:
- Demonstrate adversarial vulnerability in CNNs
- Quantify accuracy degradation under FGSM attacks
- Analyze robustness behavior across varying attack strengths (epsilon)

---

## Dataset
- **MNIST** handwritten digit dataset
- Image size: 28 × 28 (grayscale)
- Classes: Digits 0–9

---

## Model Architecture
A simple Convolutional Neural Network (CNN) was trained on MNIST:

- 1 × Convolutional layer (32 filters, 3×3)
- ReLU activation
- Fully connected layer
- Cross-entropy loss
- Adam optimizer

The model achieves ~98% accuracy on clean test data.

---

## Adversarial Attack: FGSM
The **Fast Gradient Sign Method (FGSM)** generates adversarial examples by perturbing input pixels in the direction that maximally increases the model loss:

\[
x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x J(\theta, x, y))
\]

Where:
- ε (epsilon) controls attack strength
- ∇ₓJ is the gradient of loss w.r.t. input

---

## Experiments & Results

### Clean vs Adversarial Accuracy
- **Clean Accuracy:** ~97.86%
- **FGSM Accuracy (ε = 0.25):** ~0.17%
- **Accuracy Drop:** ~97.69%

### Accuracy vs Epsilon

| Epsilon (ε) | Accuracy (%) |
|------------|-------------|
| 0.00 | 97.86 |
| 0.05 | 84.52 |
| 0.10 | 40.02 |
| 0.15 | 7.83 |
| 0.20 | 0.74 |
| 0.25 | 0.17 |

A sharp **robustness cliff** is observed beyond ε ≈ 0.1, indicating catastrophic failure under stronger adversarial perturbations.

---

## Visualization
The project includes:
- Side-by-side visualization of original and adversarial images
- Accuracy vs epsilon plot demonstrating robustness degradation

---

## Project Structure
ai-security-adversarial-attacks/
│
├── data/
├── src/
│   ├── train.py                     # Train CNN on MNIST
│   ├── attack_fgsm.py               # Generate FGSM adversarial examples
│   ├── evaluate_fgsm.py             # Clean vs FGSM accuracy evaluation
│   └── evaluate_fgsm_epsilons.py    # Accuracy vs epsilon analysis
│
├── requirements.txt
├── .gitignore
└── README.md

---
## How to run
- Install dependencies:
- ```bash
- pip install -r requirements.txt

- Train the model
- python src/train.py

-Visualize FGSM adversarial examples:
- python src/attack_fgsm.py

- Evaluate clean vs adversarial accuracy:
- python src/evaluate_fgsm.py

- Run accuracy vs epsilon analysis:
- python src/evaluate_fgsm_epsilons.py

---

## Key Learnings
- High clean accuracy does not imply robustness
- CNNs exhibit sharp accuracy collapse under gradient-based attacks
- Quantitative evaluation is essential for AI security analysis

---

## Future Work
- Implement stronger attacks (PGD)
- Explore adversarial training for robustness
- Extend evaluation to other datasets and architectures

---

## Technologies Used
- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib

---

## Author
Andrew 
B.Tech (EEE, Computer Intelligence)  
Manipal Institute of Technology
