#!/usr/bin/env python
# coding: utf-8


print("\n" + "=" * 72)
print("PRACTICAL MACHINE LEARNING - CLASSIFICATION")
print("=" * 72 + "\n")


# import packages and modules
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# ---------------------------------------
# Data preparation and data proprocessing
# ---------------------------------------


# load dataset and perform data preprocessing
penguins = sns.load_dataset('penguins')
# remove samples containing missing values
penguins_classification = penguins.dropna().copy()
# remove duplicate records
penguins_classification = penguins_classification.drop_duplicates()


# select input features
X = penguins_classification[['bill_length_mm', 'bill_depth_mm',
	'flipper_length_mm', 'body_mass_g']].copy()
# select target variable (label)
y = penguins_classification[['species']].copy()


# encode categorical target labels
from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()
y['species'] = encoder.fit_transform(y['species'])


# split dataset into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y,
	test_size=0.2, random_state=123)
print(f"Training set contains {len(X_train)} examples, "
	f"and Testing set contains {len(X_test)} examples.")


# standardize input features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------------------------------------
# Initialize classifiers and train models
# ---------------------------------------


# define a function to visualize confusion matrix
from sklearn.metrics import confusion_matrix
def plot_confusion_matrix(conf_matrix, title, fig_name=None):
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='OrRd',
                xticklabels=["Adelie", "Chinstrap", "Gentoo"],
                yticklabels=['Adelie', 'Chinstrap', 'Gentoo'],
                cbar=True)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title)
    plt.tight_layout()
    if fig_name:
        plt.savefig(fig_name, dpi=300, bbox_inches='tight')
    # plt.show()
    plt.close()


# define a function to visualize decision boundaries
from sklearn.base import clone
def plot_decision_boundaries(model_builder, fig_name=None,
    model_type="sklearn", epochs=100, batch_size=16,
    learning_rate=0.001):
    # feature pairs
    feature_pairs = [
        ('bill_length_mm', 'bill_depth_mm'),
        ('bill_length_mm', 'flipper_length_mm'),
        ('bill_length_mm', 'body_mass_g')
    ]

    # create a figure with three subplots
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    # mesh resolution
    h = 0.01

    for ax, (x_feat, y_feat) in zip(axes, feature_pairs):
        # select features and labels
        X_vis = penguins_classification[[x_feat, y_feat]]
        y_vis = y['species']

        X_train, X_test, y_train, y_test = train_test_split(
            X_vis, y_vis, test_size=0.2, random_state=123, stratify=y_vis
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        # construct a fresh model
        temp_model = model_builder()

		# perform model-specific training
        if model_type == "sklearn":
        	temp_model.fit(X_train_scaled, y_train.values.ravel())
        elif model_type == "keras":
        	temp_model.fit(X_train_scaled, y_train.values.ravel(),
		        epochs=epochs, batch_size=batch_size, verbose=0)
        elif model_type == "pytorch":
        	# convert features to PyTorch tensors
        	X_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
        	y_tensor = torch.tensor(y_train.values.ravel(),dtype=torch.long)
        	# create dataset and dataloader
        	dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        	loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        	criterion = nn.CrossEntropyLoss()
        	optimizer = optim.Adam(temp_model.parameters(), lr=learning_rate)
        	# training
        	temp_model.train()
        	for epoch in range(epochs):
        		for X_batch, y_batch in loader:
        			# forward propagation
        			outputs = temp_model(X_batch)
        			# calculate loss
        			loss = criterion(outputs, y_batch)
        			# backpropagatioin
        			optimizer.zero_grad()
        			loss.backward()
        			optimizer.step()
        else:
        	raise ValueError("model_type must be 'sklearn', 'keras', or 'pytorch'")

        # mesh grid
        x_min, x_max = X_train_scaled[:, 0].min() - 1, X_train_scaled[:, 0].max() + 1
        y_min, y_max = X_train_scaled[:, 1].min() - 1, X_train_scaled[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.arange(x_min, x_max, h),
            np.arange(y_min, y_max, h)
        )

		# perform model-specific predictions
        grid = np.c_[xx.ravel(), yy.ravel()]
        if model_type == "sklearn":
        	Z = temp_model.predict(grid)
        elif model_type == "keras":
        	Z_probs = temp_model.predict(grid, verbose=0)
        	Z = np.argmax(Z_probs, axis=1)
        elif model_type == "pytorch":
        	grid_tensor = torch.tensor(grid, dtype=torch.float32)
        	temp_model.eval()
        	with torch.no_grad():
        		Z_logits = temp_model(grid_tensor)
        		Z = torch.argmax(Z_logits, dim=1).numpy()
        # reshape predictions
        Z = Z.reshape(xx.shape)

        # plot decision boundary
        ax.contourf(xx, yy, Z, alpha=0.2)

        # plot training points
        scatter = ax.scatter(
            X_train_scaled[:, 0], X_train_scaled[:, 1],
            c=y_train, edgecolor='k', s=40, alpha=0.75
        )

        ax.set_xlabel(f'{x_feat} (scaled)', fontsize=13)
        ax.set_ylabel(f'{y_feat} (scaled)', fontsize=13)

    # add a shared legend
    handles, labels = scatter.legend_elements()
    fig.legend(handles, ['Adelie', 'Chinstrap', 'Gentoo'], loc='upper center', ncol=3)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if fig_name:
        plt.savefig(fig_name, dpi=300, bbox_inches='tight')
    # plt.show()
    plt.close()





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- k-Nearest Neighbors\n")

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score

# initialize a kNN classifier with 3 nearest neighbors
knn_model = KNeighborsClassifier(n_neighbors=3)
# train kNN model using scaled training data
knn_model.fit(X_train_scaled, y_train.values.ravel())
# predict target labels for scaled testing data
knn_y_pred = knn_model.predict(X_test_scaled)
# evaluate model performance using accuracy score
knn_score = accuracy_score(y_test, knn_y_pred)

# print accuracy score and classification report
print("Accuracy for k-Nearest Neighbors:", knn_score)
print("\nClassification Report:\n",
	classification_report(y_test, knn_y_pred))

# compute and visualize confusion matrix
knn_cm = confusion_matrix(y_test, knn_y_pred)
plot_confusion_matrix(knn_cm,
	"Confusion Matrix for k-Nearest Neighbors",
	"knn-confusion-matrix.png")

# construct a temporary model and visualize its decision boundaries
def build_knn_model():
    return KNeighborsClassifier(n_neighbors=3)
plot_decision_boundaries(build_knn_model,
	"knn-decision-boundary.png")





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Logistic Regression\n")

from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(random_state=123)
lr_model.fit(X_train_scaled, y_train.values.ravel())
lr_y_pred = lr_model.predict(X_test_scaled)
lr_score = accuracy_score(y_test, lr_y_pred)

print("Accuracy for Logistic Regression:", lr_score)
print("\nClassification Report:\n",
	classification_report(y_test, lr_y_pred))

# compute and visualize confusion matrix
lr_cm = confusion_matrix(y_test, lr_y_pred)
plot_confusion_matrix(lr_cm,
	"Confusion Matrix for Logistic Regression",
	"lr-confusion-matrix.png")

# construct a temporary model and visualize its decision boundaries
def build_lr_model():
    return LogisticRegression(random_state=123)
plot_decision_boundaries(build_lr_model,
	"lr-decision-boundary.png")





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Naive Bayes\n")

from sklearn.naive_bayes import GaussianNB

gauss_nb_model = GaussianNB()
gauss_nb_model.fit(X_train_scaled, y_train.values.ravel())
gauss_nb_y_pred = gauss_nb_model.predict(X_test_scaled)
gauss_nb_score = accuracy_score(y_test, gauss_nb_y_pred)

print("Accuracy for Gaussian Naive Bayes:", gauss_nb_score)
print("\nClassification Report:\n",
	classification_report(y_test, gauss_nb_y_pred))

# compute and visualize confusion matrix
gauss_nb_cm = confusion_matrix(y_test, gauss_nb_y_pred)
plot_confusion_matrix(gauss_nb_cm,
	"Confusion Matrix for (Gaussian) Naive Bayes",
	"gauss-nb-confusion-matrix.png")

# construct a temporary model and visualize its decision boundaries
def build_gauss_nb_model():
    return GaussianNB()
plot_decision_boundaries(build_gauss_nb_model,
	"gauss-nb-decision-boundary.png")





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Support Vector Machine\n")

from sklearn.svm import SVC

svm_model = SVC(kernel='rbf', C=10.0, gamma=1.00, random_state=123)
svm_model.fit(X_train_scaled, y_train.values.ravel())
svm_y_pred = svm_model.predict(X_test_scaled)
svm_score = accuracy_score(y_test, svm_y_pred)

print("Accuracy for Support Vector Machine:", svm_score)
print("\nClassification Report:\n",
	classification_report(y_test, svm_y_pred))

# compute and visualize confusion matrix
svm_cm = confusion_matrix(y_test, svm_y_pred)
plot_confusion_matrix(svm_cm,
	"Confusion Matrix for Support Vector Machine",
	"svm-confusion-matrix.png")

# construct a temporary model and visualize its decision boundaries
def build_svm_model():
    return SVC(kernel='rbf', C=10.0, gamma=1.00, random_state=123)
plot_decision_boundaries(build_svm_model,
	"svm-decision-boundary-c10.0-g1.00.png")





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Decision Tree\n")

from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(max_depth=5, random_state = 123)
dt_model.fit(X_train_scaled, y_train.values.ravel())
dt_y_pred = dt_model.predict(X_test_scaled)
dt_score = accuracy_score(y_test, dt_y_pred)

print("Accuracy for Decision Tree:", dt_score)
print("\nClassification Report:\n",
	classification_report(y_test, dt_y_pred))

# compute and visualize confusion matrix
dt_cm = confusion_matrix(y_test, dt_y_pred)
plot_confusion_matrix(dt_cm,
	"Confusion Matrix for Decision Tree", 
	"dt-confusion-matrix.png")

# construct a temporary model and visualize its decision boundaries
def build_dt_model():
    return DecisionTreeClassifier(max_depth=5, random_state = 123)
plot_decision_boundaries(build_dt_model,
	"dt-decision-boundary.png")


# visualize a decision tree structure
from sklearn.tree import plot_tree

def plot_tree_structure(model, feature_names,
    fig_name=None, title=None):
    plt.figure(figsize=(20, 8))
    plot_tree(model, feature_names=feature_names,
        class_names=encoder.classes_, filled=True, rounded=True,
        fontsize=10)
    plt.title(title, fontsize=16)
    plt.tight_layout()
    if fig_name:
        plt.savefig(fig_name, dpi=300, bbox_inches='tight')
    # plt.show()
    plt.close()

plot_tree_structure(model=dt_model, feature_names=X.columns,
    fig_name="dt-tree-structure.png",
    title="Decision Tree Structure for Penguins Classification"
)


# visualize feature importance for tree-based models
def plot_feature_importance(model, feature_names,
    fig_name=None, title=None):
    # get feature importance
    importances = model.feature_importances_
    # sort features by importance
    indices = np.argsort(importances)

    plt.figure(figsize=(8, 4))
    bars = plt.barh(
        np.array(feature_names)[indices], importances[indices],
        color="tab:orange", alpha=0.75
    )
    # ddd importance values
    plt.bar_label(bars, fmt="%.3f", padding=4)
    # adjust x-axis
    plt.xlim(0, max(importances) * 1.12)

    plt.xlabel("Feature Importance")
    plt.ylabel("Features")
    plt.title(title, fontsize=12)
    plt.tight_layout()
    if fig_name:
        plt.savefig(fig_name, dpi=300, bbox_inches="tight")
    # plt.show()
    plt.close()


plot_feature_importance(
    model=dt_model, feature_names=X.columns,
    fig_name="dt-feature-importance.png",
    title="Feature Importance --- Decision Tree"
)





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Random Forest\n")

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=100, 
    max_depth=20, random_state=123)
rf_model.fit(X_train_scaled, y_train.values.ravel())
rf_y_pred = rf_model.predict(X_test_scaled)
rf_score = accuracy_score(y_test, rf_y_pred)

print("Accuracy for Random Forest:", rf_score)
print("\nClassification Report:\n",
	classification_report(y_test, rf_y_pred))

# compute and visualize confusion matrix
rf_cm = confusion_matrix(y_test, rf_y_pred)
plot_confusion_matrix(rf_cm,
	"Confusion Matrix for Random Forest", 
    "rf-confusion-matrix.png")

# construct a temporary model and visualize its decision boundaries
def build_rf_model():
    return RandomForestClassifier(n_estimators=100, 
    max_depth=20, random_state=123)
plot_decision_boundaries(build_rf_model,
	"rf-decision-boundary.png")


# visualize a decision tree structure
plot_tree_structure(model=rf_model.estimators_[0],
	feature_names=X.columns,
    fig_name="rf-tree-structure.png",
    title="First Decision Tree in Random Forest"
)


# visualize feature importance for tree-based models
plot_feature_importance(
    model=rf_model, feature_names=X.columns,
    fig_name="rf-feature-importance.png",
    title="Feature Importance --- Random Forest"
)





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Gradient Boosting\n")

from sklearn.ensemble import GradientBoostingClassifier

gb_model = GradientBoostingClassifier(n_estimators=100, 
	learning_rate=0.1, max_depth=5, random_state=123)
gb_model.fit(X_train_scaled, y_train.values.ravel())
gb_y_pred = gb_model.predict(X_test_scaled)
gb_score = accuracy_score(y_test, gb_y_pred)

print("Accuracy for Gradient Boosting:", gb_score)
print("\nClassification Report:\n", 
	classification_report(y_test, gb_y_pred))

# compute and visualize confusion matrix
gb_cm = confusion_matrix(y_test, gb_y_pred)
plot_confusion_matrix(gb_cm,
	"Confusion Matrix for Gradient Boosting", 
    "gb-confusion-matrix.png")

# construct a temporary model and visualize its decision boundaries
def build_gb_model():
    return GradientBoostingClassifier(n_estimators=100,
	learning_rate=0.1, max_depth=5, random_state=123)
plot_decision_boundaries(build_gb_model,
	"gb-decision-boundary.png")


# visualize a decision tree structure
plot_tree_structure(model=gb_model.estimators_[0, 0],
	feature_names=X.columns,
    fig_name="gb-tree-structure.png",
    title="First Decision Tree in Gradient Boosting"
)


# visualize feature importance for tree-based models
plot_feature_importance(
    model=gb_model, feature_names=X.columns,
    fig_name="gb-feature-importance.png",
    title="Feature Importance --- Gradient Boosting"
)





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Multi-Layer Perceptron\n")

from sklearn.neural_network import MLPClassifier
mlp_model = MLPClassifier(hidden_layer_sizes=(16,),
	activation='relu', max_iter=1000, random_state=123)
mlp_model.fit(X_train_scaled, y_train.values.ravel())

# print MLP network information
print("Number of layers (including input and output):", mlp_model.n_layers_)
print("Input layer size:", mlp_model.coefs_[0].shape[0])
print("Output layer size:", mlp_model.coefs_[-1].shape[1])
print("Hidden layer sizes:", [coef.shape[1] for coef in mlp_model.coefs_[:-1]])


mlp_y_pred = mlp_model.predict(X_test_scaled)
mlp_score = accuracy_score(y_test, mlp_y_pred)
print("Accuracy for Multi-Layer Perceptron:", mlp_score)
print("\nClassification Report:\n",
	classification_report(y_test, mlp_y_pred))

# compute and visualize confusion matrix
mlp_cm = confusion_matrix(y_test, mlp_y_pred)
plot_confusion_matrix(mlp_cm,
	"Confusion Matrix for Multi-Layer Perceptron",
    "mlp-confusion-matrix.png")

# construct a temporary model and visualize its decision boundaries
def build_mlp_model():
    return MLPClassifier(hidden_layer_sizes=(16,),
	activation='relu', max_iter=1000, random_state=123)
plot_decision_boundaries(build_mlp_model,
	"mlp-decision-boundary.png")





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Neural Network using Keras")

import tensorflow as tf

# sets seeds for keras
tf.keras.utils.set_random_seed(123)

tf.config.optimizer.set_experimental_options({
    'disable_meta_optimizer': True
})

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout

# initialize a keras classifier
keras_model = Sequential([
    Input(shape=(X_train_scaled.shape[1],)), # four input features
    Dense(32, activation="relu"), Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(8, activation="relu"),
    Dense(3, activation="softmax") # three output classes
])

# display model architecture & number of parameters
keras_model.summary()

# compile keras model with optimizer and loss function
from keras.optimizers import Adam
keras_model.compile(
    optimizer=Adam(),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'], run_eagerly=True
)

# visualize evolution of training loss over training epochs
history = keras_model.fit(X_train_scaled, y_train.values.ravel(), 
	batch_size=16, epochs=100, verbose=1)
plt.figure(figsize=(6, 4.5))
sns.lineplot(x=history.epoch, y=history.history['loss'], 
    c="tab:orange", alpha=0.75, label='Training Loss')
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.tight_layout()
plt.savefig("keras-loss-vs-epochs.png", dpi=300, bbox_inches='tight')
# plt.show()
plt.close()


# predict class probabilities for test data
keras_y_pred_probs = keras_model.predict(X_test_scaled)
# convert predicted probabilities into class labels
keras_y_pred = np.argmax(keras_y_pred_probs, axis=1)
# retrieve true class labels
y_true = y_test.values.ravel()

# evaluate model's predictive performance
keras_score = accuracy_score(y_true, keras_y_pred)
print("Accuracy for Neutron Network (Keras):", keras_score)
print("\nClassification Report:\n",
	classification_report(y_true, keras_y_pred))


# compute and visualize confusion matrix
keras_cm = confusion_matrix(y_true, keras_y_pred)
plot_confusion_matrix(keras_cm,
	"Confusion Matrix for Neural Network (Keras)",
    "keras-confusion-matrix.png")


# construct a temporary model and visualize its decision boundaries
def build_keras_model():
    model = Sequential([
        Input(shape=(2,)),
    	Dense(32, activation="relu"),
        Dense(16, activation='relu'),
        Dense(8, activation='relu'),
        Dense(3, activation='softmax')
    ])
    model.compile(
    	optimizer=Adam(), loss='sparse_categorical_crossentropy',
    	metrics=['accuracy'], run_eagerly=True
    )
    return model
plot_decision_boundaries(build_keras_model,
	"keras-decision-boundary.png",
    model_type="keras", epochs=100, batch_size=16)





print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Neural Network using PyTorch\n")

import torch
import torch.nn as nn
import torch.optim as optim

# set random seed for reproducibility
torch.manual_seed(123)
np.random.seed(123)

# convert dataset to PyTorch tensors
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
X_test_tensor  = torch.tensor(X_test_scaled,  dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values.ravel(), dtype=torch.long)
y_test_tensor  = torch.tensor(y_test.values.ravel(),  dtype=torch.long)


class PyTorchNN(nn.Module):
    def __init__(self, input_dim=4, num_classes=3):
        super(PyTorchNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, num_classes)
        )
    def forward(self, x):
        return self.network(x)

# initialise a pytorch model
pytorch_model = PyTorchNN(
    input_dim=X_train_scaled.shape[1],
    num_classes=3
)

# loss function and optimiser
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(pytorch_model.parameters(), lr=0.001)

# training pytorch model
epochs = 100
pytorch_model.train()
for epoch in range(epochs):
    # perform forward propagation
    outputs = pytorch_model(X_train_tensor)
    # calculate loss
    loss = criterion(outputs, y_train_tensor)
    # perform backpropagation
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# evaluation mode's predictive performance
pytorch_model.eval()
with torch.no_grad():
    outputs = pytorch_model(X_test_tensor)
    # get predicted class
    _, predicted = torch.max(outputs, 1)
    pytorch_y_pred = predicted.numpy()
y_true = y_test.values.ravel()

pytorch_score = accuracy_score(y_true, pytorch_y_pred)
print("\nAccuracy for Neural Network (PyTorch):", pytorch_score)
print("\nClassification Report:\n",
	classification_report(y_true, pytorch_y_pred))


# compute and visualize confusion matrix
pytorch_cm = confusion_matrix(y_true, pytorch_y_pred)
plot_confusion_matrix(pytorch_cm,
	"Confusion Matrix for Neural Network (PyTorch)",
	"pytorch-confusion-matrix.png")


# construct a temporary model and visualize its decision boundaries
def build_pytorch_model():
	return nn.Sequential(
		nn.Linear(2, 32), nn.ReLU(),
		nn.Linear(32, 16), nn.ReLU(),
		nn.Linear(16, 8), nn.ReLU(),
		nn.Linear(8, 3)
    )
plot_decision_boundaries(build_pytorch_model,
	"pytorch-decision-boundary.png",
	model_type="pytorch", epochs=100,
    batch_size=16, learning_rate=0.001
)



# -----------------------------------------------------
# Compare model performance across different algorithms
# -----------------------------------------------------



print("\n" + "=" * 56)
print("PRACTICAL MACHINE LEARNING -- Comparison of Model Performance")


# comparison of accuracy scores
scores = {"Neural Network (PyTorch)": pytorch_score,
		"Neural Network (Keras)": keras_score,
		"Multi-Layer Perceptron": mlp_score,
		"Gradient Boosting": gb_score,
		"Random Forest": rf_score,
		"Decision Tree": dt_score,
		"Support Vector Machine": svm_score,
		"Logistic Regression": lr_score,
		"k-Nearest Neighbors": knn_score
}

# convert to lists for plotting
model_names = list(scores.keys())
accuracy_scores = list(scores.values())

plt.figure(figsize=(8, 5))
plt.barh(model_names, accuracy_scores, color='tab:orange', alpha=0.75)
plt.xlabel('Accuracy scores')
plt.xlim(0.80, 1.02)
plt.xticks(np.arange(0.80, 1.02, 0.05))

# annotate bars
for i, score in enumerate(accuracy_scores):
    plt.text(score + 0.006, i, f'{score:.2f}', va='center')
plt.tight_layout()
plt.savefig("model-accuracy-score.png", dpi=300, bbox_inches='tight')
# plt.show()



# comparison of confusion matrices
cm_list = [knn_cm, lr_cm, svm_cm, dt_cm, rf_cm, gb_cm,
	mlp_cm, keras_cm, pytorch_cm]

fig, axs = plt.subplots(3, 3, figsize=(10, 8))
axs = axs.flatten()
heatmaps = []
vmin = min(map(np.min, cm_list))
vmax = max(map(np.max, cm_list))
subtitle = ["k-Nearest Neighbors", "Logistic Regression",
			"Support Vector Machine", "Decision Tree", 
			"Random Forest", "Gradient Boosting", 
            "Multi-Layer Perceptron", "Neural Network (Keras)",
            "Neural Network (PyTorch)"]

# plot heatmaps with consistent vmin/vmax
for i, data in enumerate(cm_list):
    hm = sns.heatmap(data, annot=True, ax=axs[i], cmap='OrRd', 
    			cbar=False, vmin=vmin, vmax=vmax,
    			xticklabels=["A", "C", "G"],
    			yticklabels=['A', 'C', 'G'])
    axs[i].set_title(subtitle[i])
    heatmaps.append(hm)

# create a universal colorbar
cbar_ax = fig.add_axes([0.92, 0.05, 0.03, 0.86])
plt.colorbar(heatmaps[0].collections[0], cax=cbar_ax)

# adjust layout
plt.subplots_adjust(left=0.02, right=0.9, bottom=0.02, top=0.98)
plt.savefig("model-confusion-matrix.png", dpi=300, bbox_inches='tight')
# plt.show()

