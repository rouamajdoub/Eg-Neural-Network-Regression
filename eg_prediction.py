# eg_prediction.py
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os
import random

# -------------------------
# reproducibility
seed = 42
np.random.seed(seed)
tf.random.set_seed(seed)
random.seed(seed)

# -------------------------
# 1) define Eg(x,y) polynomial (given)
def Eg_function(x, y):
    # x, y can be numpy arrays
    return (1.35
            + 0.668 * x
            - 1.068 * y
            + 0.758 * x**2
            + 0.078 * y**2
            - 0.069 * x * y
            - 0.322 * x**2 * y
            + 0.03 * x * y**2)

# -------------------------
# 2) generate dataset
n_samples = 5000  # increase if you want smoother surface / more training
x = np.random.rand(n_samples)
y = np.random.rand(n_samples)
Eg = Eg_function(x, y)

df = pd.DataFrame({'x': x, 'y': y, 'Eg': Eg})
os.makedirs('output', exist_ok=True)
df.to_csv('output/data.csv', index=False)
print("Saved dataset to output/data.csv ({} samples)".format(len(df)))

# -------------------------
# 3) train/test split (70% training as requested)
X = df[['x', 'y']].values
y_target = df['Eg'].values.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y_target, train_size=0.7, random_state=seed, shuffle=True)

# -------------------------
# 4) scale inputs (fit only on train)
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

# (optionally scale outputs if needed; here Eg values are small so we keep them unscaled)
# if you scale outputs, remember to invert transform for reporting.

# Save scaler parameters
np.save('output/X_mean.npy', scaler_X.mean_)
np.save('output/X_scale.npy', scaler_X.scale_)

# -------------------------
# 5) build model (simple DNN)
def build_model():
    inp = keras.Input(shape=(2,))
    x = layers.Dense(64, activation='relu')(inp)
    x = layers.Dense(64, activation='relu')(x)
    # optionally try dropout or more layers if underfitting/overfitting
    out = layers.Dense(1, activation='linear')(x)
    model = keras.Model(inputs=inp, outputs=out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss='mse',
                  metrics=['mse'])
    return model

model = build_model()
model.summary()

# -------------------------
# 6) training
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
]

history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.1,  # 10% of training set used for validation
    epochs=200,
    batch_size=32,
    callbacks=callbacks,
    verbose=2
)

# save model
model.save('output/eg_model_tf.keras')

# -------------------------
# 7) evaluation on test set
test_results = model.evaluate(X_test_scaled, y_test, verbose=0)
test_mse = test_results[0]
test_rmse = np.sqrt(test_mse)
print(f"Test MSE: {test_mse:.6f}, Test RMSE: {test_rmse:.6f}")

# -------------------------
# 8) plots: loss curve
plt.figure(figsize=(6,4))
plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.xlabel('epoch')
plt.ylabel('MSE loss')
plt.legend()
plt.tight_layout()
plt.savefig('output/loss_curve.png', dpi=150)
plt.show()
plt.close()
print("Saved loss curve to output/loss_curve.png")

# -------------------------
# 9) prediction surface: compare true vs predicted on a grid
# create a grid for visualization
grid_n = 60
gx = np.linspace(0,1,grid_n)
gy = np.linspace(0,1,grid_n)
GX, GY = np.meshgrid(gx, gy)
grid_xy = np.column_stack([GX.ravel(), GY.ravel()])
grid_xy_scaled = scaler_X.transform(grid_xy)
pred_grid = model.predict(grid_xy_scaled).reshape(GX.shape)
true_grid = Eg_function(GX, GY)

# save a small sample CSV of predictions vs true
pred_df = pd.DataFrame({
    'x': grid_xy[:,0],
    'y': grid_xy[:,1],
    'Eg_true': true_grid.ravel(),
    'Eg_pred': pred_grid.ravel()
})
pred_df.to_csv('output/grid_predictions.csv', index=False)
print("Saved grid predictions to output/grid_predictions.csv")

# 3D scatter plot (pred vs true)
from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(grid_xy[:,0], grid_xy[:,1], true_grid.ravel(), s=6, label='True', marker='o', alpha=0.6)
ax.scatter(grid_xy[:,0], grid_xy[:,1], pred_grid.ravel(), s=6, label='Pred', marker='^', alpha=0.6)
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('Eg (eV)')
ax.legend()
plt.tight_layout()
plt.savefig('output/3d_true_vs_pred.png', dpi=150)
plt.close()
print("Saved 3D comparison to output/3d_true_vs_pred.png")

# -------------------------
# 10) Final metrics to include in report
y_test_pred = model.predict(X_test_scaled)
from sklearn.metrics import mean_squared_error
mse_test = mean_squared_error(y_test, y_test_pred)
rmse_test = np.sqrt(mse_test)
print(f"Final test MSE (sklearn): {mse_test:.6f}, RMSE: {rmse_test:.6f}")

# Save small report text
with open('output/report_summary.txt', 'w') as f:
    f.write(f"Samples: {n_samples}\n")
    f.write("Train/Test split: 70/30\n")
    f.write("Model: Dense(64)-Dense(64)-Dense(1), activations relu/linear\n")
    f.write(f"Test MSE: {mse_test:.6f}\n")
    f.write(f"Test RMSE: {rmse_test:.6f}\n")
    f.write("Files saved: data.csv, eg_model_tf/, loss_curve.png, 3d_true_vs_pred.png, grid_predictions.csv\n")

print("Done. Check the 'output' directory for saved files and figures.")
if __name__ == "__main__":
    print("Script is running...")
