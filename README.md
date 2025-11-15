🧠 Neural Network Approximation of Eg(x, y)

This project implements a Deep Neural Network regression model to approximate a non-linear polynomial function 
Eg(x,y).
The goal is to train a model that learns the mapping from (x, y) to the computed band-gap-like value Eg.

The entire pipeline is automatic:
✔ dataset generation
✔ train/test split (70/30)
✔ feature scaling
✔ model training + early stopping
✔ evaluation
✔ 2D and 3D visualization
✔ saving the model + results

📌 1. Project Overview

The function being approximated is:

𝐸
𝑔
(
𝑥
,
𝑦
)
=
1.35
+
0.668
𝑥
−
1.068
𝑦
+
0.758
𝑥
2
+
0.078
𝑦
2
−
0.069
𝑥
𝑦
−
0.322
𝑥
2
𝑦
+
0.03
𝑥
𝑦
2
Eg(x,y)=1.35+0.668x−1.068y+0.758x
2
+0.078y
2
−0.069xy−0.322x
2
y+0.03xy
2

A dataset of 5000 random points is generated in the domain:

𝑥
∈
[
0
,
1
]
,
𝑦
∈
[
0
,
1
]
x∈[0,1],y∈[0,1]

The neural network learns this mapping using supervised learning.

📌 2. Technologies Used

Python

TensorFlow / Keras

NumPy

Pandas

Scikit-learn

Matplotlib

mpl_toolkits.mplot3d

📌 3. Model Architecture

The DNN used is:

Input layer: 2 features (x, y)

Hidden Layer 1: Dense(64), ReLU

Hidden Layer 2: Dense(64), ReLU

Output Layer: Dense(1), Linear

Optimizer: Adam (1e-3)
Loss: Mean Squared Error (MSE)
Training: EarlyStopping (patience=15)

📌 4. Folder Structure
project/
│
├── eg_prediction.py          # Main script
├── output/
│   ├── data.csv
│   ├── X_mean.npy
│   ├── X_scale.npy
│   ├── loss_curve.png
│   ├── 3d_true_vs_pred.png
│   ├── grid_predictions.csv
│   └── eg_model_tf.keras
│
└── README.md

📌 5. How to Run the Script
1. Install dependencies
pip install tensorflow numpy pandas scikit-learn matplotlib

2. Run the script
python eg_prediction.py

Output files will be generated in the output/ directory.
📌 6. Results Produced

After running the code, the following files are created:

✔ loss_curve.png

Shows training and validation MSE during learning.

✔ 3d_true_vs_pred.png

Visualization comparing:

True Eg(x,y)

Predicted Eg(x,y)

✔ grid_predictions.csv

Contains a grid of sampled points with:

x

y

true Eg

predicted Eg

✔ Trained model file

eg_model_tf.keras

📌 7. Evaluation Metrics

Performance is computed on a 30% test set:

Test MSE

Test RMSE

These values appear in the console and in:

output/report_summary.txt

📌 8. Purpose of the Project

This mini-project demonstrates:

Neural network regression

Function approximation

Proper ML workflow (dataset → training → evaluation)

Saving models and visualizing results

It can be used for academia, research introduction, or as a portfolio ML project.
