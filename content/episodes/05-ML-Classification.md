# Supervised Learning (I): Classification


Yesterday, we introduced the fundamental principles and key concepts of ML. We also discussed the focus of this workshop: exploring how ML can be applied to scientific data and research problems. In particular, we looked at the general workflow of a ML project, with an emphasis on data preparation and preprocessing. This included essential steps such as handling missing values and encoding categorical variables to make the data suitable for ML algorithms.

In this episode, we will move from data preparation to specific ML tasks, focusing on **classification**, a fundamental type of supervised learning. Classification aims to train a model to assign data samples to predefined categories based on their features. Using the Penguins dataset as an example, we will explore several representative classification algorithms, including k-Nearest Neighbors (kNN), Logistic Regression, Support Vector Machines (SVM), Decision Trees, and Neural Networks. We will train these models, and then evaluate their predictive performance using metrics such as accuracy, confusion matrices, and decision boundary visualizations.


:::{objectives}
- Explain the fundamental concepts of classification, including input features, output labels, and common classification algorithms.
- Preprocess the Penguins dataset by handling missing values and encoding categorical features.
- Implement classification models using representative algorithms, including k-Nearest Neighbors (kNN), Logistic Regression, Naive Bayes, Support Vector Machine (SVM), Decision Tree, Random Forest, Gradient Boosting, Multi-Layer Perceptron (MLP), and Deep Neural Networks (DNN).
- Evaluate and compare model performance using accuracy scores, confusion matrices, and decision boundary visualizations.
:::


:::{instructor-note}
- 50 min teaching/demonstration
- 50 min exercises
:::


## 1. Classification and Data Preprocessing


### 1.1 Introduction to classification


Classification is a supervised ML task in which a model predicts discrete class labels based on input features. It involves training the model on labeled data so that it can assign new and unseen data to predefined categories or classes by learning patterns from the training dataset.


:::{note}
We can only predict labels that are represented in the training dataset. For example, if the training dataset contains only two classes, cats and dogs, the model can only classify new animals as either a cat or a dog. It cannot recognize or assign a new class, such as a bird, because it has not been trained to identify that category.
:::


Depending on the number of classes (labels), a classification task can be either binary classification (two classes) or multiclass classification (more than two classes).
- **Binary classification**: The model predicts one of two possible classes. For example, classifying animals as either cats or dogs, or emails as either spam or not spam.
- **Multiclass classification**: The model predicts one of more than two possible classes. For example, classifying images into categories such as cats, dogs, or birds.


In this episode, we will perform a supervised classification task to categorize penguins into three species (Adelie, Chinstrap, and Gentoo), based on their physical measurements, such as flipper length, body mass, and other features. We will build and train several classifiers using a range of representative ML algorithms, from relatively simple methods such as k-Nearest Neighbors (kNN) to advanced approaches, including neural networks.
Once the models are trained, we will use them to predict the species of penguins in unseen data and evaluate their performance using metrics such as accuracy, confusion matrices, and decision boundary visualizations.


### 1.2 Data preparation


In the previous episode, [Episode 4: Data Preparation for Machine Learning](./04-data-preparation-for-ML.md), we discussed data preparation steps, including handling missing values, detecting outliers, and encoding categorical variables.


In this episode, we will revisit these data preparation and preprocessing steps, with particular emphasis on encoding categorical variables. The Palmer Penguins dataset contains three categorical variables: `island`, `sex`, and `species`.
We will use `LabelEncoder()` to transform these categorical variables into numerical representations. Practical code examples are provided in the accompanying [Jupyter Notebook](../jupyter-notebooks/05-ML-Classification.ipynb)) and [Python script](../code-examples/05-ML-Classification.py).


```python
# load dataset and perform data preprocessing
penguins = sns.load_dataset('penguins')
# remove samples containing missing values
penguins_classification = penguins.dropna()
# remove duplicate records
penguins_classification = penguins_classification.drop_duplicates()

from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()

# encode species column (0 = Adelie, 1 = Chinstrap, 2 = Gentoo)
penguins_classification['species'] = encoder.fit_transform(penguins_classification['species'])

# encode island column (0=Biscoe, 1=Dream, 2=Torgersen)
penguins_classification['island'] = encoder.fit_transform(penguins_classification['island'])

# encode sex column (0=Female, 1=Male)
penguins_classification['sex'] = encoder.fit_transform(penguins_classification['sex'])
```


:::{figure} ../images/classification/encode-categorical-variables.png
:align: center
:width: 80%

:::
<div style="margin-bottom: 2em;"></div>


:::{discussion}

Among the three categorical variables in this dataset, which one should we select as the target variable for our classification task? Why this variable, and why not the other two?
:::


For the classification task, we will use the categorical variable `species` as the target variable (label) and the remaining numerical variables as features to train the model and then to predict the species of penguins.


### 1.3 Data preprocessing


In this episode, data processing will focus on two essential steps: **data splitting** and **feature scaling**


#### Data splitting


Data splitting involves two important substeps: splitting into features and labels, and splitting into training and testing sets.


The first step is to separate the dataset into features and labels.
- **Features** (also known as predictors or independent variables) are the input variables used by the model to make predictions.
- **Labels** (also called target variables) represent the outcomes that the model aims to predict.


```python
penguins_classification = penguins.dropna().copy()
penguins_classification = penguins_classification.drop_duplicates()

# select input features
X = penguins_classification[['bill_length_mm', 'bill_depth_mm',
	'flipper_length_mm', 'body_mass_g']].copy()

# select target variable (label)
y = penguins_classification[['species']].copy()
```


The second step is to split the Penguins dataset into training and testing sets:
- **Training set** is used to train the ML models, allowing them to learn patterns and relationships from the data.
- **Testing set** is reserved for evaluating the trained models' performance on unseen data, helping us assess how well they generalize to new data.


A common practice is to allocate 80% of the data for training and the remaining 20% for testing. This provides sufficient data for model training while retaining a meaningful portion to evaluate model's performance.
This split can be easily performed using the `train_test_split()` function from `sklearn.model_selection`.
Setting a fixed `random_state` ensures that the split is reproducible, allowing us to obtain consistent results across multiple runs.


```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y,
	test_size=0.2, random_state=123)

print(f"Training set contains {len(X_train)} examples, "
	f"and Testing set contains {len(X_test)} examples.")
```


:::{callout} Additional considerations for training–testing data splitting
:class: dropdown

When splitting a dataset into training and testing sets, there are several important considerations.
- First, we should pay attention to **class imbalance**.
	- If some classes are much more frequent than others (*i.e.*, 90% of the cat-and-dog dataset consists of cats, while only 10% consists of dogs), a random split may result in different class distributions in the training and testing sets.
	- This can affect both model training and performance evaluation.
	- A common solution for classification tasks is to use **stratified sampling**, which preserves approximately the same proportion of each class in both sets.
	- In scikit-learn, this can be achieved by setting `stratify=y` in the `train_test_split()` function.
- Second, we should pay attention to data shuffling before splitting the dataset.
	- For independent and identically distributed data, shuffling generally helps ensure that both sets are representative of the overall dataset.
	However, we should avoid shuffling when the order of observations carries important information.
	- **Time-series data requires a different splitting strategy**. Unlike conventional classification or regression datasets, time-series observations have a temporal dependency: future observations should not be used to predict the past. Therefore, we should split the data chronologically, using earlier observations for training and later observations for testing, rather than randomly shuffling the data. This helps prevent data leakage and provides a more realistic assessment of how well the model performs when predicting future observations. In scikit-learn, the `TimeSeriesSplit()` function from `sklearn.model_selection` can be used to perform time-aware cross-validation.

Overall, the choice of splitting strategy should depend on the characteristics of the dataset and the ML task.
:::


#### Feature scaling


Let's look at the numerical features in more detail. We can see that bill depth has values around 20, flipper length is around 200, while body mass is much larger, typically ranging from 4000 to 5000.
Because these features have very different numerical scales, some ML algorithms may give more importance to features with larger values. 
This means that features with larger numerical values may have a greater influence on the learning process, potentially resulting in biased or less accurate models.

So, how can we make sure that all numerical features contribute more equally to model training? We can use a technique called **feature scaling**, which brings numerical features onto comparable scales. In the next step, we will explore two commonly used methods: **normalization** and **standardization**.


**Normalization**, also known as **Min-Max scaling**, rescales numerical features to a fixed range, typically [0, 1]. It works by subtracting the minimum value of a feature from each data point and then dividing the result by the difference between the maximum and minimum values. The formula is:
:::{math}
X\_scaled = \frac{(X - X\_min)}{(X\_max - X\_min)}
:::
This method is particularly useful when the feature distribution is not Gaussian or when a ML algorithm requires input values within a specific range. For example, neural networks often use activation functions that work well with inputs scaled to a range such as [0, 1].


**Standardization**, also known as **Z-score normalization**, transforms numerical features so that they have a mean of 0 and a standard deviation of 1. It works by subtracting the mean value (μ) of a feature from each data point and then dividing the result by the feature's standard deviation (σ). The formula is:
:::{math}
X\_scaled = \frac{X - \mu}{\sigma}.
:::
Unlike Min-Max scaling, standardization does not restrict feature values to a fixed range and is generally **less sensitive to extreme values**. It is often preferred for ML algorithms that work better with centered and scaled data, such as support vector machines (SVM) and principal component analysis (PCA).


:::{callout} Normalization *vs.* Standardization
:class: dropdown

Both Min-Max normalization and Z-score standardization have their own advantages and limitations.
- Min-Max normalization rescales features to a fixed range, typically [0, 1], making it particularly useful when an algorithm requires bounded input values, such as some neural network applications.
	- However, it is sensitive to outliers because extreme values determine the scaling range.
- Standardization, on the other hand, transforms features to have a mean of 0 and a standard deviation of 1.
	- It is often preferred for algorithms such as SVM and PCA, which work better with centered and scaled data.
	- However, it is also sensitive to outliers, as extreme values can affect the mean and standard deviation.

There is no universally best scaling method; the choice depends on the characteristics of the dataset and the ML algorithm being used.
- Min-Max normalization may be more suitable for naturally bounded data, such as image pixel values.
- Standardization is often a good choice for algorithms that benefit from features centered around zero.
	- Standardization is often preferable to Min-Max scaling when mild outliers are present, but it is not robust to extreme outliers..
	- If the dataset contains substantial outliers, we may also consider more robust alternatives, such as `RobustScaler()`, which uses the median and interquartile range (IQR) instead of the mean and standard deviation.

In practice, it is often useful to experiment with different scaling methods and compare their impact on model performance.
:::


In scikit-learn, these transformations can be easily applied using the `MinMaxScaler` and `StandardScaler` classes. These scalers learn the necessary parameters (such as the minimum, maximum, and mean values) from the training data and then apply the same transformations consistently to both the training and testing datasets.
In this episode, we will apply feature standardization to both the training and testing sets. As an exercise, you can also experiment with Min-Max scaling and compare how the two scaling methods affect model performance.


```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```


### 1.4 Model training workflow


After preparing the Penguins dataset by handling missing values, encoding categorical variables, and splitting it into features/labels and training/testing sets, the next step is to train several classifiers using the penguins’ physical measurements.


In this episode, we will experiment with instance-based, probability-based, hyperplane-based, tree-based, and neural network-based algorithms. Each of these algorithms offers a different approach to recognizing patterns and making predictions on unseen data. By applying them to the same prepared dataset, we can make a fair and meaningful comparison of their predictive performance.


The workflow for training and evaluating a classification model generally follows these steps:
- Choose a model class and import it, for example, `from sklearn.XXXX import XXX`.
- Set the model’s hyperparameters by creating an instance of the class with the desired values, for example, `xxx_model = XXX(<... hyperparameters ...>)`.
- Train the model on the preprocessed training data using the `.fit()` method: `xxx_model.fit(X_train_scaled, y_train.values.ravel())`.
- Make predictions on the testing data using the `.predict()` method: `xxx_y_pred = xxx_model.predict(X_test_scaled)`.
- Evaluate model performance using appropriate metrics, such as accuracy: `xxx_score = accuracy_score(y_test, xxx_y_pred)`.
- Visualize the results, for example, by plotting a confusion matrix or other diagnostic charts to gain further insight into model’s performance.


## 2. k-Nearest Neighbors (kNN)


### 2.1 Introduction to kNN


One simple and widely used classification method is the k-Nearest Neighbors (kNN) algorithm. kNN is a non-parametric, instance-based approach that predicts a sample's label by considering the majority class of its *k* closest neighbors in the training set. Unlike many other ML algorithms, **kNN does not have a traditional training phase**. Instead, it simply **stores training data and performs necessary calculations when making a prediction**. This is why kNN is called a **lazy learner**: it is easy to implement, but making predictions can be computationally expensive, especially when working with large datasets.


The following example illustrates how kNN classifies a new query point. Given a query point, kNN first calculates its distance to every point in the training set. It then identifies the *k* closest points, and the class that appears most frequently among these neighbors is assigned as the predicted label for the query point.
The choice of *k* is important for the model's performance. A small *k* may make the model too sensitive to noise, while a large *k* may lead to overly smooth decision boundaries, making it harder to capture important local patterns.


:::{figure} ../images/classification/knn-example.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


### 2.2 Training a kNN model

Let’s create a kNN model. Here, we set `k = 3`, meaning that the algorithm will consider the 3 nearest neighbors to determine the class of a query point. We then "train" the model on the training set using the `.fit()` method.

```python
from sklearn.neighbors import KNeighborsClassifier

# initialize a kNN classifier with 3 nearest neighbors
knn_model = KNeighborsClassifier(n_neighbors=3)

# train kNN model using scaled training data
knn_model.fit(X_train_scaled, y_train.values.ravel())
```


### 2.3 Evaluating model performance


#### Classification report


After fitting the kNN model to the training set, we use the trained model to predict the species on the testing set and evaluate its performance.


In classification tasks, model predictions are compared with the ground-truth labels to evaluate model's performance. This comparison is often summarized using four key concepts: True Positive (**TP**), True Negative (**TN**), False Positive (**FP**), and False Negative (**FN**).


:::{figure} ../images/classification/confusion-matrix.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


These four outcomes form the basis for several commonly used evaluation metrics which provides a comprehensive summary of the model's classification performance.
- **Accuracy** measures the proportion of correctly classified instances (both positive and negative) among all instances.
- **Precision** quantifies the proportion of instances predicted as positive that are actually positive.
- **Sensitivity** (**Recall**) measures the proportion of actual positive instances that are correctly identified by the model.
- **F1-score** represents the harmonic mean of precision and sensitivity, providing a balance between the two metrics.
	- It is particularly useful when dealing with imbalanced class distributions, as it accounts for both false positives and false negatives.


```python
# predict target labels for scaled testing data
knn_y_pred = knn_model.predict(X_test_scaled)

# evaluate model performance using accuracy score
from sklearn.metrics import classification_report, accuracy_score
knn_score = accuracy_score(y_test, knn_y_pred)

# print accuracy score and classification report
print("Accuracy for k-Nearest Neighbors:", knn_score)
print("\nClassification Report:\n", classification_report(y_test, knn_y_pred))
```

:::{figure} ../images/classification/knn-classification-report.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


#### Confusion matrix


In addition to the evaluation metrics mentioned above, the model's performance can also be summarized using a **confusion matrix**, which provides a tabular representation of the four classification outcomes and illustrates how effectively the model distinguishes between different classes.


For a multiclass problem like the Penguins dataset, the confusion matrix is an **N x N** matrix, where N represents the number of target classes (here, **N=3** for the three penguins species).
Each cell *(i,j)* shows the number of instances where the true class was *i* and the model predicted class *j*. Diagonal elements correspond to correct predictions, while off-diagonal elements indicate misclassifications. This visualization provides an intuitive overview of how often the model predicts correctly and where it tends to make errors.


```python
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

knn_cm = confusion_matrix(y_test, knn_y_pred)

plot_confusion_matrix(knn_cm, "Confusion Matrix for k-Nearest Neighbors")
```


:::{figure} ../images/classification/knn-confusion-matrix.png
:align: center
:width: 60%

The first row: there are 28 Adelie penguins in the test data, and all these penguins are identified as Adelie (valid). The second row: there are 20 Chinstrap pengunis in the test data, with 2 identified as Adelie (invalid), and 18 identified as Chinstrap (valid). The third row: there are 19 Gentoo penguins in the test data, and all these penguins are identified as Gentoo (valid).
:::


#### Decision boundary visualization


**Decision boundaries** define the regions of a feature space in which a classification model assigns different class labels. They separate regions belonging to different predicted classes and can be represented as lines in 2D, planes in 3D, or hyperplanes in higher dimensions.
The shape of decision boundaries, whether linear or complex and irregular, depends on the model type, its parameters, the selected features, and the distribution of the training data.


Visualizing decision boundaries helps interpret model behavior, compare classification algorithms, and understand how models separate different classes. Simple, **smooth boundaries may indicate better generalization**, **while highly irregular boundaries can suggest overfitting**.


Run the code example in the [Jupyter Notebook](../jupyter-notebooks/05-ML-Classification.ipynb)) or [Python script](../code-examples/05-ML-Classification.py) to visualize the decision boundaries of the kNN model, as shown below.


:::{figure} ../images/classification/knn-decision-boundary.png
:align: center
:width: 100%
:::


:::{warning}
The choice of *k* can greatly affect the accuracy of kNN. Always try multiple *k* values and compare their performance. For the Penguins dataset, test different *k* values (*e.g.*, 3, 5, 7, 9, …) to find the optimal *k* that gives the best classification results (accuracy score).
:::


## 3. Probability-Based Classification Methods


### 3.1 Logistic Regression


**Logistic Regression** is a basic and widely used classification algorithm for predicting categorical outcomes. Despite its name, it is actually not a regression algorithm. Instead, it is a classification method that predicts the **probability** of an instance belonging to a particular class.
- For binary classification, it uses the logistic (or **sigmoid**) function to convert a linear combination of input features into a probability between 0 and 1.
	- The predicted probability is then compared with a threshold, typically 0.5, to determine the final class.
- For multiclass classification, logistic regression can be extended using methods such as One-vs-Rest (OvR) or softmax regression.
	- In OvR, a separate binary classifier is trained for each class. For example, when classifying different flower species, each classifier treats one species as the positive class (blue area) and all the remaining species as the negative class (red area).
	- Instead of training separate binary classifiers, softmax regression calculates the probabilities of all classes at the same time, assigning each instance to the class with the highest predicted probability.


:::{figure} ../images/classification/lr-example.png
:align: center
:width: 100%

(Upper left) the sigmoid function; (upper middle) the softmax regression process: three input features to the softmax regression model resulting in three output vectors where each contains the predicted probabilities for three possible classes; (upper right) a bar chart of softmax outputs in which each group of bars represents the predicted probability distribution over three classes; (lower subplots) three binary classifiers distinguish one class from the other two classes using the OvR approach.
:::


The process of creating a Logistic Regression model and fitting it to the training data is very similar to the approach used for the kNN model described above, with the main difference being the choice of classifier. A code example and the resulting confusion matrix and decision boundary plots are provided below.

```python
from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(random_state=123)
lr_model.fit(X_train_scaled, y_train.values.ravel())
lr_y_pred = lr_model.predict(X_test_scaled)
lr_score = accuracy_score(y_test, lr_y_pred)

print("Accuracy for Logistic Regression:", lr_score)
print("\nClassification Report:\n", classification_report(y_test, lr_y_pred))

lr_cm = confusion_matrix(y_test, lr_y_pred)
plot_confusion_matrix(lr_cm, "Confusion Matrix for Logistic Regression")
```

:::{figure} ../images/classification/lr-confusion-matrix.png
:align: center
:width: 60%
:::
<div style="margin-bottom: 2em;"></div>


:::{figure} ../images/classification/lr-decision-boundary.png
:align: center
:width: 100%
:::
<div style="margin-bottom: 2em;"></div>


### 3.2 Naive Bayes (Optional)


The **Naive Bayes** algorithm is a simple yet powerful probabilistic classification algorithm based on [Bayes' Theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem).
It predicts the class of a new instance by calculating the probability of that instance belonging to each possible class and selecting the class with the highest probability.


Suppose we have a penguin with the following measurements: bill length = 39.1 mm, bill depth = 18.7 mm, flipper length = 191 mm, and body mass = 4250 g. We want to predict which species this penguin belongs to based on these features.


| Feature | Adelie | Chinstrap | Gentoo |
| :-----: | :----: | :-------: | :----: |
| Bill length = 39.1 mm | 0.20 | 0.30 | 0.50 |
| Bill depth = 18.7 mm | 0.80 | 0.10 | 0.10 |
| Flipper length = 191 mm | 0.30 | 0.60 | 0.10 |
| Body mass = 4250 g | 0.20 | 0.10 | 0.70 |
| Raw probability <br> (multiplication) | 0.0096 | 0.0018 | 0.00035 |
| Normalized probability | 81.63% | 15.31% | 2.98% |


The algorithm is called *naive* because it makes a simplifying assumption: **all input features are conditionally independent given the class label**, which often does not hold in practice and may introduce bias, potentially affecting model's predictive performance.
However, this independence assumption greatly simplifies computations by allowing conditional probabilities to be expressed as the product of individual feature probabilities.
Given an input instance, the algorithm calculates the **posterior probability** for each class and assigns the instance to the class with the highest probability.


:::{note}
Naive Bayes is **particularly suitable for classification problems in which features are approximately conditionally independent given the target class**.
- It is widely applied in domains such as natural language processing, spam detection, sentiment analysis, medical diagnosis, and document classification.
	- For example, in spam detection, the occurrence of different words can provide relatively independent evidence for determining whether an email is spam.
- However, the independence assumption does not mean that features must be completely uncorrelated.
	- Naive Bayes can still perform well when **features are moderately correlated**, although strong dependencies may reduce its classification performance or lead to less reliable probability estimates.
- Therefore, Naive Bayes is especially effective in applications where features provide relatively independent information about the target class.
:::


::::{callout} **Logistic Regression** *vs.* **Naive Bayes**
:class: dropdown

Both Logistic Regression and Naive Bayes are **probabilistic classifiers** that estimate the probability of an observation belonging to a particular class based on its features. However, they differ in how they calculate these probabilities:
- Logistic Regression directly models the probability of a class given the input features.
- Naive Bayes uses Bayes' theorem to calculate class probabilities based on the likelihood of the observed features and the prior probabilities of the classes.


The two algorithms also differ in their underlying approaches, assumptions, and decision boundaries. The following example compares their decision boundaries on a synthetic dataset with two features. It illustrates a fundamental difference: Logistic Regression learns a decision boundary directly, whereas Naive Bayes models the feature distributions for each class and uses them to make predictions.


:::{figure} ../images/classification/lr-vs-gauss-nb.png
:align: center
:width: 80%
:::


Logistic Regression is a **discriminative** model that directly estimates the probability of a data point belonging to a particular class.
- It learns the relationship between input features and class labels by fitting a weighted combination of features and transforming the result into probabilities.
- For example, in the Penguins dataset, Logistic Regression uses features such as bill length and flipper length to predict the penguin species. It assumes a *linear relationship* between the features and the log-odds of the classes.
- Logistic Regression does not require features to be independent and can handle *moderately correlated features*.
	- However, it may *struggle with complex, non-linear relationships* unless additional feature engineering is applied.


Naive Bayes is a **generative** model that uses Bayes' theorem to estimate the probability of a class given the observed features. It assumes that features are conditionally independent given the class.
- For example, in the Penguins dataset, Naive Bayes estimates the likelihood of observing features such as bill length, bill depth, and flipper length for each species.
	- It then combines these likelihoods with the prior probabilities of the species to predict the most likely class.
- Although the independence assumption may not always hold in practice (*e.g.*, bill length and bill depth may be correlated), **it simplifies computation and makes Naive Bayes particularly efficient for high-dimensional datasets**.
	- It generally requires less preprocessing and is not sensitive to feature scaling.
	- However, it may perform less effectively when features have strong dependencies or when the data does not follow the assumed probability distributions.
	- For continuous features, for example, Gaussian Naive Bayes assumes that each feature follows a Gaussian distribution within each class.


| Aspect | Logistic Regression | Naive Bayes |
| :----: | :-----------------: | :---------: |
| Model type | Discriminative | Generative |
| Main approach | Directly models class probabilities | Uses Bayes' theorem |
| Independence assumption | Not required | Assumes conditional independence |
| Decision boundary | Linear by default | Depends on feature distributions |
| Feature scaling | Often beneficial | Generally not required |
| Correlated features | Can handle correlation | Strong dependencies can be problematic |
| Training speed | Generally fast | Very fast |
| Typical applications | Classification, risk prediction | Spam detection, text classification |

Logistic Regression learns how to separate classes directly, while Naive Bayes learns how features are distributed within each class. Both estimate class probabilities, but they use different assumptions and approaches to make predictions.
::::


Below is a code example demonstrating how to train a **Gaussian Naive Bayes** classifier on the Penguins dataset. Gaussian Naive Bayes assumes that the features follow a Gaussian (normal) distribution within each class, making it suitable for continuous numerical features such as bill length, bill depth, flipper length, and body mass.


```python
from sklearn.naive_bayes import GaussianNB

gauss_nb_model = GaussianNB()
gauss_nb_model.fit(X_train_scaled, y_train.values.ravel())
gauss_nb_y_pred = gauss_nb_model.predict(X_test_scaled)
gauss_nb_score = accuracy_score(y_test, gauss_nb_y_pred)

print("Accuracy for Gaussian Naive Bayes:", gauss_nb_score)
print("\nClassification Report:\n",
	classification_report(y_test, gauss_nb_y_pred))

gauss_nb_cm = confusion_matrix(y_test, gauss_nb_y_pred)
plot_confusion_matrix(gauss_nb_cm,
	"Confusion Matrix for (Gaussian) Naive Bayes")
```


:::{figure} ../images/classification/gauss-nb-confusion-matrix.png
:align: center
:width: 60%
:::
<div style="margin-bottom: 2em;"></div>


:::{figure} ../images/classification/gauss-nb-decision-boundary.png
:align: center
:width: 100%
:::
<div style="margin-bottom: 2em;"></div>


## 4. Support Vector Machine (SVM)


Previously, we presented an example using a Logistic Regression classifier, which produces a **linear decision boundary** to separate classes based on their features. It works particularly well when the data is linearly separable, and the decision boundary is typically located where the predicted probabilities of two classes are equal, indicating that the model is less certain when classifying data points near the decision boundary.


For example, consider a simple scenario where two classes are well separated by a large gap, such as distinguishing cats from dogs based on their weight and size.
In this case, Logistic Regression faces an inherent limitation, as multiple linear decision boundaries can separate the two classes, as shown in the below. The algorithm does not have an inherent mechanism for selecting a single optimal boundary when several valid linear separators exist within the wide margin between the classes.
As a result, it may place the decision boundary somewhere in that gap, creating a broad, undefined region with little or no supporting data.
This raises an important question: which decision boundary is truly optimal, and how can we assess its ability to generalize to unseen data?


:::{figure} ../images/classification/svm-example-large-gap.png
:align: center
:width: 80%
:::


### 4.1 Introduction to support vector machine


To better handle these situations, we can use the **Support Vector Machine** (**SVM**) algorithm. Unlike Logistic Regression, **SVM aims to maximize the margin**, which is the distance between the decision boundary and the closest data points from each class. These closest points are called **support vectors**, as illustrated in the figure below.
When there is a wide gap between two classes, SVM uses this space to position the decision boundary as close as possible to the center of the gap while maximizing the margin. This helps create a more stable and reliable classifier, especially when the classes are clearly separated.


While Logistic Regression uses all data points to estimate class probabilities, SVM mainly relies on the most important ones: the **data points closest to the decision boundary**. This makes SVM less sensitive to changes in data points far from the boundary (outliers) and helps it find a clear separation between classes.


:::{figure} ../images/classification/svm-example-with-max-margin-separation.png
:align: center
:width: 80%

The SVM classification boundary for distinguishing cats and dogs based on ear length and weight. The solid black line represents the maximum margin hyperplane (decision boundary), while the dashed green lines indicate the positive and negative hyperplanes that define the margin. The black circles highlight the support vectors --- the critical data points that determine the width of the margin.
:::


### 4.2 Training a SVM model

To implement SVM, we use **SVC** (Support Vector Classification) from `sklearn.svm`. It provides different kernels that determine the shape of decision boundary. By default, it uses the `rbf` (Radial Basis Function) kernel, which can learn complex, non-linear decision boundaries by implicitly mapping the input features into a higher-dimensional space.
Other available options include `linear`, `poly`, and `sigmoid`. You can experiment with these kernels to explore how different choices affect the shape of the decision boundary and the model's classification performance.


When using the `rbf` kernel, two key hyperparameters are needed to configure an SVC model: `C` (regularization strength) and `gamma` (kernel coefficient). These parameters control how the model balances the margin width against classification accuracy.
The following code example demonstrates how to use SVC with the `rbf` kernel to classify penguin species.


```python
from sklearn.svm import SVC

svm_model = SVC(kernel='rbf', C=10.0, gamma=1.00, random_state=123)
svm_model.fit(X_train_scaled, y_train.values.ravel())
svm_y_pred = svm_model.predict(X_test_scaled)
svm_score = accuracy_score(y_test, svm_y_pred)

print("Accuracy for Support Vector Machine:", svm_score)
print("\nClassification Report:\n", classification_report(y_test, svm_y_pred))

svm_cm = confusion_matrix(y_test, svm_y_pred)
plot_confusion_matrix(svm_cm, "Confusion Matrix for Support Vector Machine")
```


:::{figure} ../images/classification/svm-confusion-matrix.png
:align: center
:width: 60%
:::
<div style="margin-bottom: 2em;"></div>


:::{figure} ../images/classification/svm-decision-boundary-c10.0-g1.00.png
:align: center
:width: 100%
:::
<div style="margin-bottom: 2em;"></div>


### 4.3 Influence of hyperparameters on decision boundary


For the `rbf` kernel, we can control trade-off between margin width and classification accuracy by adjusting hyperparameters such as `C` (regularization strength) and `gamma` (kernel coefficient).
- Small gamma values (*e.g.*, 0.10) make each point’s influence spread out over a large area, resulting in a smoother, simpler decision boundary that may appear almost linear.
- Large gamma values (*e.g.*, 10.0) make each point’s influence very localized, allowing decision boundary to bend sharply around points and capture more complex patterns in data, but potentially leading to overfitting.


:::{figure} ../images/classification/svm-decision-boundary-c10.0-g0.10.png
:align: center
:width: 100%
:::


:::{figure} ../images/classification/svm-decision-boundary-c10.0-g10.0.png
:align: center
:width: 100%
:::
<div style="margin-bottom: 2em;"></div>


## 5. Tree-Based Classification Methods


### 5.1 Decision Tree


The **Decision Tree** algorithm is a versatile and highly *interpretable* method for classification tasks. Its core idea is to **recursively split the dataset into smaller subsets based on feature thresholds, creating a tree-like structure of decisions that maximizes the separation of target classes**.
You can think of it as asking a series of simple yes/no questions to split the data into smaller groups. Each question focuses on a particular feature and helps narrow down the possible class.


For example, a decision tree can classify cats and dogs based on two or three features, such as ear shape, body size, or tail length. It does this by asking a series of simple questions about these features, such as "Is the weight less than 3.0 kg?" or "Is the tail length less than 9.0 cm?" Based on the answers, the algorithm progressively splits the data into smaller groups until it can make a final prediction.


:::{figure} ../images/classification/dt-example.png
:align: center
:width: 100%

(Upper): Decision boundary separating cats and dogs based on two features (ear length and weight), along with the corresponding decision tree structure.
(lower): Decision boundaries separating cats and dogs based on three features (ear length, weight, and tail length), and the corresponding decision tree structure.
:::


How can we evaluate the effectiveness of a Decision Tree? More specifically, how can we measure how well it separates different classes at each decision point (also known as a node)?
Ideally, each split should create smaller groups containing mostly samples from the same class, that is we want to **minimize the impurity of each node**.


Decision Trees use different measures of impurity to determine which feature and threshold provide the best split. The two most common measures are Gini Impurity and Entropy.
- **Gini Impurity** measures the probability of incorrectly classifying a randomly selected sample if its class label is assigned based on the class distribution within the node.
	- A lower Gini Impurity indicates that the node contains samples that mostly belong to the same class.
	- A value of zero means the node is completely pure, containing only one class.
	- For a detailed mathematical explanation of how to calculate Gini Impurity before and after a Decision Tree split, please refer to [this link](https://hpc.pages.naiss.se/training/classical_ml/day1/theory1/#32-how-a-tree-picks-the-best-split).
- **Entropy** measures the uncertainty or disorder in a node based on the distribution of its class labels.
	- Higher entropy means the classes are more mixed, while lower entropy means one class dominates.
	- Like Gini Impurity, entropy reaches zero when all samples in a node belong to the same class.


Below is a code example demonstrating the Decision Tree classifier applied to the penguins classification task.


```python
from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(max_depth=5, random_state = 123)
dt_model.fit(X_train_scaled, y_train.values.ravel())
dt_y_pred = dt_model.predict(X_test_scaled)
dt_score = accuracy_score(y_test, dt_y_pred)

print("Accuracy for Decision Tree:", dt_score)
print("\nClassification Report:\n", classification_report(y_test, dt_y_pred))

dt_cm = confusion_matrix(y_test, dt_y_pred)
plot_confusion_matrix(dt_cm, "Confusion Matrix for Decision Tree")
```

:::{figure} ../images/classification/dt-confusion-matrix.png
:align: center
:width: 60%
:::


:::{figure} ../images/classification/dt-decision-boundary.png
:align: center
:width: 100%
:::
<div style="margin-bottom: 2em;"></div>


#### Visualizing tree structure

In addition to the classification report and confusion matrix, we can also visualize the tree structure to better understand how penguins are classified based on their physical characteristics. This allows us to follow the sequence of decisions at each node and see how different features and thresholds are used to distinguish between penguin species.


```python
from sklearn.tree import plot_tree

def plot_tree_structure(model, feature_names,
    fig_name=None, title=None):
    plt.figure(figsize=(20, 8))
    plot_tree(model, feature_names=feature_names,
        class_names=encoder.classes_, filled=True, rounded=True,
        fontsize=10)
    plt.title(title, fontsize=16)
    plt.tight_layout()

plot_tree_structure(model=dt_model, feature_names=X.columns)
```


:::{figure} ../images/classification/dt-tree-structure.png
:align: center
:width: 100%
:::
<div style="margin-bottom: 2em;"></div>


#### Feature importance


In addition to the confusion matrix, we can gain further insight into which input features contribute most to the model's predictions, which is known as **feature importance**.
It helps answer an important question: Which features matter most when the model makes predictions?
- In Decision Trees, Random Forests, and Gradient Boosting (which we will explore in the following sections), feature importance is typically measured by how much a feature reduces impurity (*e.g.*, Gini Impurity or Entropy) across tree splits, or how much it improves the model's predictive performance.
- Features that produce greater reductions in impurity are considered more important.
- Importance scores are often normalized to sum to 1, making it easier to compare features and rank them according to their contribution to model's predictions.


Below is a code example showing how to calculate feature importance scores and visualize them using a bar plot.


```python
def plot_feature_importance(model, feature_names, fig_name=None, title=None):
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

plot_feature_importance(model=dt_model, feature_names=X.columns)
```


:::{figure} ../images/classification/dt-feature-importance.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>



### 5.2 Ensemble learning methods


While Decision Trees are easy to interpret and visualize, they also have some notable limitations.
- One major issue is their tendency to **overfit the training data**, especially when the tree is allowed to grow too deep without constraints such as maximum depth or minimum samples per split.
	- As a result, the model may learn noise and unnecessary details in the training data, leading to poor performance on unseen data.
- Decision Trees are also **sensitive to small changes in dataset**.
	- Even a few noisy measurements or slight variations in the training samples can produce a significantly different tree structure, making the model less stable and reliable.
- Furthermore, a single Decision Tree is often considered **a weak learner**, as its predictive performance may be limited when dealing with complex patterns.


A natural way to overcome these limitations is to **combine multiple weak classifiers to build a stronger and more reliable model**. This approach is known as **Ensemble Learning**.
By combining several models, we can often improve prediction accuracy, reduce overfitting, and make the overall model more stable.
Depending on how the individual classifiers (*e.g.*, Decision Trees) are trained and combined, ensemble methods can be broadly divided into two main approaches: Bagging and Boosting.
- **Bagging** (**Bootstrap Aggregating**): Multiple models are trained independently on random subsets of data, and their predictions are voted on (for classification) or averaged (for regression).
	- [**Random Forest**](https://en.wikipedia.org/wiki/Random_forest) is a classic example of bagging, where multiple Decision Trees are trained on different bootstrap samples to produce a more stable and accurate model.
- **Boosting**: Models are trained sequentially, with each new model focusing on correcting the errors made by previous models. By gradually improving on earlier predictions, the models work together to build a stronger and more accurate classifier.
	- Popular examples include [AdaBoost](https://en.wikipedia.org/wiki/AdaBoost), [Gradient Boosting](https://en.wikipedia.org/wiki/Gradient_boosting), and [XGBoost](https://en.wikipedia.org/wiki/XGBoost).


:::{figure} ../images/classification/ensemble-learning-methods.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


Additionally, we can combine different models to build a **meta-model**, which learns how to best combine their predictions. For example, we can first train a Decision Tree, a SVM, and a Logistic Regression model, and then use another Logistic Regression model as the meta-model to learn how to combine their predictions. This approach is known as **Stacking** (**Stacked Generalization**).


#### Random Forest


A **Random Forest** extends the concept of decision trees by combining a large ensemble of individual trees, **each trained on a randomly selected subset of the training data and a random subset of features**. 
The following code example demonstrates how to apply a Random Forest classifier to the penguin classification task.


```python
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=123)
rf_model.fit(X_train_scaled, y_train.values.ravel())
rf_y_pred = rf_model.predict(X_test_scaled)
rf_score = accuracy_score(y_test, rf_y_pred)
```


Here, we adopt two hyperparameters to configure the Random Forest model.
- `n_estimators` specifies the number of decision trees in the Random Forest.
	- In this example, the forest consists of 100 trees, each making its own prediction.
	- The final classification is determined by combining the predictions (votes) of all trees.
	- Increasing the number of trees generally leads to more stable and reliable predictions, although it also increases training time and computational cost.
- `max_depth` sets the maximum depth of each decision tree.
	- A value of 20 means that a tree may ask at most 20 consecutive questions before making a prediction.
	- This parameter limits the complexity of individual trees and helps reduce the risk of overfitting.


Run the code in [Jupyter Notebook](../jupyter-notebooks/05-ML-Classification.ipynb) and [Python script](../code-examples/05-ML-Classification.py) to explore the results in greater detail, including classification reports, confusion matrices, feature importance, and visualizations of individual decision tree structures within the Random Forest.


#### Gradient Boosting (Optional)


Instead of training trees independently, boosting builds them sequentially. Each new tree focuses on correcting the errors made by the previous trees, allowing the ensemble to gradually improve its predictive performance.
**Gradient Boosting** is a specific boosting technique in which each new tree is trained to reduce the errors made by the existing ensemble by minimizing a loss function.
The following code example uses `GradientBoostingClassifier` to classify penguin species.
The hyperparameter `learning_rate` controls the magnitude of each update, determining how much each newly added decision tree contributes to the ensemble model.


```python
from sklearn.ensemble import GradientBoostingClassifier

gb_model = GradientBoostingClassifier(n_estimators=100, 
	learning_rate=0.1, max_depth=5, random_state=123)
gb_model.fit(X_train_scaled, y_train.values.ravel())
gb_y_pred = gb_model.predict(X_test_scaled)
gb_score = accuracy_score(y_test, gb_y_pred)
```


::::{callout} Summary of tree-based classification methods
:class: dropdown

:::{figure} ../images/classification/evolution-tree-methods.png
:align: center
:width: 80%
:::

The progression from a single Decision Tree to Random Forest and then to Gradient Boosting shows how tree-based methods have developed in modern ML.
- **Decision Trees** use a sequence of decisions based on input features to make predictions.
- **Bagging** (**Bootstrap Aggregating**) trains multiple decision trees independently on different random samples of training data and combines their predictions to improve stability and reduce variance.
- **Random Forest** extends bagging by training each tree on a bootstrap sample of data and a random subset of features, introducing greater diversity among the trees.
- **Boosting** builds decision trees sequentially, with each new tree attempting to correct the errors made by the previous trees.
- **Gradient Boosting** uses the gradient of a loss function to guide each new tree in improving the predictions of the existing ensemble.
- **XGBoost** is an optimized implementation of Gradient Boosting that incorporates regularization and computational improvements to achieve efficient and accurate predictions.

Random Forest is a good starting point for building a baseline model, while Gradient Boosting can often achieve excellent results on structured data, such as ecological measurements, especially when key hyperparameters, such as the learning rate and tree depth, are carefully tuned.
::::


## 6. Neural Network-Based Classification Methods


### 6.1 The perceptron model


The perceptron model was introduced by Frank Rosenblatt as a simplified computational model inspired by the way biological neurons process information in human brain. 
Each perceptron (also called an artificial neuron, as illustrated in the figure below) performs the following steps:
- Input: Receives one or more input values (`x_1`, `x_2`, ..., `x_n`), typically representing features from training dataset, expressed as numerical values.
- Processing: Performs three main operations:
	- Calculates the weighted sum of these inputs, where `w_1`, `w_2`, ..., `w_n` represent the corresponding weights.
	- Adds a bias term (`w_{n+1}` or `b`) to the weighted sum.
	- Applies an activation function to the resulting value.
- Output: Produces a single output value as the final prediction of the model.


The perceptron can be mathematically expressed using the following formula:
:::{math}
y = f(\sum_i (w_ix_i + b))\,.
:::


:::{figure} ../images/classification/perceptron-model.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


### 6.2 The activation function


An **activation function** is a mathematical function that transforms the weighted sum of a perceptron's inputs into its output.
Below are some commonly used activation functions in neural networks models. Each function has its own characteristics, but their main purpose is to **introduce non-linearity**, allowing network to learn complex patterns and relationships in the data.
- **Sigmoid** has a characteristic S-shaped curve and maps input values to a range between 0 and 1, making it particularly useful for binary classification tasks.
- **Hyperbolic tangent** (**tanh**) is similar to the sigmoid function, but maps input values to a range between -1 and 1, which can provide stronger gradients during training.
- **Rectified Linear Unit** (**ReLU)** outputs zero for negative inputs and the input value itself for positive inputs, making it computationally efficient and a popular choice in many neural network architectures.
- **Linear** simply returns the input value without any transformation, serving as a reference for understanding how a neuron behaves without introducing non-linearity.


:::{figure} ../images/classification/perceptron-activation-function.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


### 6.3 The multilayer perceptron (MLP) model


The perceptron model is relatively simple and can only solve basic problems. A natural way to overcome this limitation is to combine multiple perceptrons into several layers, forming a neural network known as a **Multilayer Perceptron** (**MLP**).


The image below illustrates a three-layer perceptron network with 3, 4, and 2 neurons in the input, hidden, and output layers, respectively.
- **Input layer** receives the raw input data, such as pixel values or numerical measurements, and passes them to the hidden layer.
- **Hidden layer** contains multiple neurons that process the input information and learn complex patterns in the data.
	- Here each neuron is fully connected to the neurons in the adjacent layers through weighted connections.
	- This type of model is also called a *feedforward neural network*.
- **Output layer** produces the final predictions of the network, which can represent classification results, regression values, or other task-specific outputs.


:::{figure} ../images/classification/mlp-network.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


In the penguin classification task, we implement a three-layer perceptron using scikit-learn’s `MLPClassifier`, available in the `sklearn.neural_network` module.


```python
from sklearn.neural_network import MLPClassifier

mlp_model = MLPClassifier(hidden_layer_sizes=(16,),
	activation='relu', max_iter=1000, random_state=123)

mlp_model.fit(X_train_scaled, y_train.values.ravel())
```


The model is configured with:
- An input layer matching the number of features (4 per penguin) in training dataset.
- A hidden layer with, for example, 16 neurons to capture non-linear relationships.
- An output layer with three neurons, one for each penguin class.

The MLP is configured with the following hyperparameters:
- The activation function is set to `relu` for the hidden layer.
- The maximum number of training iterations is set to 1000.
- The random seed is set to 123 to ensure reproducibility.


:::{callout} Additional MLP hyperparameters
:class: dropdown

```python
mlp_model = MLPClassifier(hidden_layer_sizes=(16,), activation='relu',
	max_iter=1000, solver='adam', alpha=0, batch_size=8,
	learning_rate='constant', learning_rate_init=0.001,
	n_iter_no_change=10, random_state=123)
```
- `solver='adam'` specifies the optimization algorithm used to update model's weights during training.
- `alpha` controls the strength of L2 regularization, which penalizes large weights. Setting it to 0 disables regularization, potentially increasing the risk of overfitting, particularly with small or noisy datasets.
- `batch_size` determines the number of training samples processed in each mini-batch. Smaller batches result in more frequent weight updates but may introduce greater variability and increase training time.
- `learning_rate` specifies the learning rate schedule. Setting it to `constant` keeps the learning rate fixed throughout training, while options such as invscaling and adaptive allow it to change during training.
- `learning_rate_init=0.001` sets the initial learning rate. A smaller value generally leads to slower but potentially more stable learning, requiring more iterations to converge.
- `n_iter_no_change=10` specifies the number of consecutive iterations without sufficient improvement in the validation score before training stops, helping avoid unnecessary computation and potentially reducing overfitting.
:::


After training the MLP model, we evaluate its performance on the testing set using accuracy and visualize the classification results by computing and plotting the confusion matrix and decision boundaries.


```python
mlp_y_pred = mlp_model.predict(X_test_scaled)
mlp_score = accuracy_score(y_test, mlp_y_pred)
print("Accuracy for Multi-Layer Perceptron:", mlp_score)
print("\nClassification Report:\n", classification_report(y_test, mlp_y_pred))

# compute and visualize confusion matrix
mlp_cm = confusion_matrix(y_test, mlp_y_pred)
plot_confusion_matrix(mlp_cm, "Confusion Matrix for Multi-Layer Perceptron")
```


:::{figure} ../images/classification/mlp-confusion-matrix.png
:align: center
:width: 60%
:::


:::{figure} ../images/classification/mlp-decision-boundary.png
:align: center
:width: 100%
:::
<div style="margin-bottom: 2em;"></div>



### 6.4 From MLPs to deep neural networks

An MLP is a foundational neural network architecture consisting of an input layer, one or more hidden layers, and an output layer. MLPs are effective at learning complex patterns and non-linear relationships, particularly in tabular data. However, traditional shallow MLP architectures, typically with one or two hidden layers, may struggle to efficiently capture the complex structures and hierarchical features present in high-dimensional or unstructured data, such as raw images, audio, and text.


To overcome these limitations, deep neural networks (DNNs) extend the MLP framework by incorporating multiple hidden layers. These additional layers enable the model to learn increasingly abstract features through hierarchical representations. For example, in image recognition, early layers may capture basic features such as edges and textures, while deeper layers combine these features to identify more complex patterns, shapes, and objects. This deeper architecture makes DNNs particularly effective for complex tasks that require hierarchical feature extraction, such as computer vision and natural language processing.


:::{callout} DNN architectures
:class: dropdown

DNNs can adopt different architectures to handle specific types of data (*e.g.*, spatial, temporal, and sequential data) and tasks more effectively.
- **Standard feedforward neural networks** consist of multiple layers of neurons, often implemented as stacked fully connected layers, through which information flows from the input layer to the output layer *without feedback connections*.
- **Convolutional neural networks** (**CNNs**) are particularly well-suited for image data. They use *convolutional layers* to automatically extract local features, such as edges, textures, and shapes. By exploiting spatial structure and sharing weights across the input, CNNs can significantly reduce the number of parameters compared with fully connected networks, often improving computational efficiency and generalization in visual tasks.
- **Recurrent neural networks** (**RNNs**) are designed for sequential data, such as time series, speech, and natural language. They use recurrent connections to maintain information across time steps, allowing the model to learn dependencies within sequences.
	- More advanced variants, such as **Long Short-Term Memory** (**LSTM**) networks and **Gated Recurrent Units** (**GRUs**), help overcome the limitations of basic RNNs by capturing longer-term dependencies more effectively.
- **Transformers** have emerged as a powerful architecture for many NLP and CV tasks.
	- Unlike traditional RNNs and CNNs, Transformers rely primarily on attention mechanisms to capture relationships between different elements in the input. This allows them to model long-range dependencies and process multiple input elements in parallel during training.
	- Transformers have become the foundation of influential models such as BERT, GPT, and Vision Transformers (ViTs).

These specialized DNN architectures illustrate how adapting network designs to the structure of the input data and the requirements of a task can improve learning efficiency and predictive performance.
:::


#### Keras


Here, we use the Keras API to build a small DNN and apply it to the penguin classification task.


When building a DNN with Keras, there are two common ways to define a model using the Sequential API: adding layers step by step or specifying all layers directly within the `Sequential()` constructor. Here, we adopt the first approach, while the second approach is demonstrated in the [Python script](../code-examples/05-ML-Classification.py) to construct the same DNN.
- We start by creating an empty model using `keras.Sequential()`, which initializes a linear container for stacking neural network layers.
- Next, we define each layer separately using the `Dense` class, specifying the number of neurons and the activation function for each layer.
- Finally, we add the defined layers to the sequential model using the `.add()` method, resulting in a trainable neural network.


```python
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Input, Dense, Dropout

# input layer
input_layer = Input(shape=(X_train_scaled.shape[1],))  # four input features

# hidden layer 1
hidden_layer1 = Dense(32, activation="relu")(input_layer)
hidden_layer1 = Dropout(0.2)(hidden_layer1)

# hidden layer 2
hidden_layer2 = Dense(16, activation="relu")(hidden_layer1)
# hidden layer 3
hidden_layer3 = Dense(8, activation="relu")(hidden_layer2)

# output layer
output_layer = Dense(3, activation="softmax")(hidden_layer3)  # three output classes

# construct model
keras_model = Model(inputs=input_layer, outputs=output_layer)

# display model architecture
keras_model.summary()
```


::::{callout} Dropout regularization
:class: dropdown

The `Dropout()` is a regularization technique in Keras used to reduce overfitting by randomly setting a fraction of input units to zero during training. For example, `Dropout(0.2)` means that 20% of the input units are randomly dropped during each training step, while the remaining units are retained.

:::{figure} ../images/classification/keras-model-dropout.png
:align: center
:width: 80%
:::
::::


We can use `keras_model.summary()` to print a concise summary of the DNN architecture. It shows the model's layers, their output shapes, and the number of trainable parameters, making it easier to understand and debug the network.


:::{figure} ../images/classification/keras-model-summary.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


Now that we have constructed a DNN that should be capable of classifying penguin species, we need to specify two key components before training: (1) a loss function to measure prediction errors and (2) an optimizer to update the model's weights during training.
- **Loss function**: For multi-class classification, we use **categorical cross-entropy**, which measures the difference between the predicted class probabilities and the true labels.
	- In Keras, this is implemented with `loss='sparse_categorical_crossentropy'`. It works naturally with the `softmax` activation function used in the output layer. For a full list of available loss functions, see the [Keras documentation](https://www.tensorflow.org/api_docs/python/tf/keras/losses>).
- **Optimizer** determins how the model's weights are updated to minimize the loss during training.
	- Keras provides several optimization algorithms, and here we use the widely adopted `Adam` (**Adaptive Moment Estimation**) optimizer with its default settings.


We use `.compile()` method to configure the model with the selected loss function and optimizer before starting the training process.


```python
# compile keras model with optimizer and loss function
from keras.optimizers import Adam
keras_model.compile(
    optimizer=Adam(),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'], run_eagerly=True
)
```


Now we are ready to train the DNN model. In this example, we vary only the number of `epochs`. **One training epoch means that every sample in the training data has been passed through the neural network once and used to update its parameters**. During training, we set `batch_size=16` to balance memory efficiency and gradient stability, and `verbose=1` to display a progress bar showing the loss and metrics for each epoch.


```python
history = keras_model.fit(X_train_scaled, y_train.values.ravel(),
	batch_size=16, epochs=100, verbose=1)
```


:::{callout} What is the difference between a step and an epoch?
:class: dropdown

Suppose we have a training dataset containing 200 samples, but the available memory is limited, allowing us to store and process features for only 16 samples at a time. Instead of loading all 200 samples into memory simultaneously, we **divide the dataset into smaller batches**, each containing 16 samples.

The **model processes one batch at a time, calculates the loss, performs backpropagation, and updates its weight parameters after each batch**.

Since 200 samples require 13 batches (200 / 16 = 12.5, rounded up), the model performs 13 steps to process the entire dataset once. After all 200 samples have been processed, one epoch is completed.

Therefore, **a step corresponds to processing one batch and updating the model's weights**, whereas **an epoch corresponds to one complete pass through the entire training dataset**.
:::


The `.fit()` method returns a `history` object, which contains a history attribute that stores the training loss and other metrics recorded at each epoch. Plotting the training loss provides valuable insights into how the model learns over time. For example, we can use Seaborn to visualize the training loss across epochs:


```python
plt.figure(figsize=(6, 4.5))
sns.lineplot(x=history.epoch, y=history.history['loss'], c="tab:orange", 
	alpha=0.75, label='Training Loss')
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.tight_layout()
```


:::{figure} ../images/classification/keras-loss-vs-epochs.png
:align: center
:width: 60%
::: 


Finally, we evaluate the model's performance on the testing set by calculating its accuracy and visualizing its classification results using a confusion matrix and decision boundaries.


```python
# predict class probabilities for test data
keras_y_pred_probs = keras_model.predict(X_test_scaled)
# convert predicted probabilities into class labels
keras_y_pred = np.argmax(keras_y_pred_probs, axis=1)
# retrieve true class labels
y_true = y_test.values.ravel()

# evaluate model's predictive performance
keras_score = accuracy_score(y_true, keras_y_pred)
print("Accuracy for Neutron Network (Keras):", keras_score)
print("\nClassification Report:\n", classification_report(y_true, keras_y_pred))

# compute and visualize confusion matrix
keras_cm = confusion_matrix(y_true, keras_y_pred)
plot_confusion_matrix(keras_cm, "Confusion Matrix for Neural Network (Keras)")
```


:::{figure} ../images/classification/keras-confusion-matrix.png
:align: center
:width: 60%
:::


:::{figure} ../images/classification/keras-decision-boundary.png
:align: center
:width: 100%
:::
<div style="margin-bottom: 2em;"></div>


#### Pytorch (Optional)


In addition to TensorFlow/Keras, we can also use PyTorch to construct and train a DNN model. Once the model has been trained on the training dataset, it can be used to perform predictive analysis on unseen data, allowing us to evaluate its ability to generalise to new observations.


It should be noted that, before training a DNN model using PyTorch, an additional preprocessing step is required to convert the datasets into PyTorch tensors, as PyTorch models require tensor inputs to perform computations and learn model parameters.
In the code snippet, the input features are converted to float32 tensors, while the target labels are converted to long (integer) tensors. This ensures that the data has the appropriate format and data types for training and evaluating the PyTorch model.


```python
# convert dataset to PyTorch tensors
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
X_test_tensor  = torch.tensor(X_test_scaled,  dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values.ravel(), dtype=torch.long)
y_test_tensor  = torch.tensor(y_test.values.ravel(),  dtype=torch.long)
```


The PyTorch model is constructed by defining a custom class, here it is `PyTorchNN`, that inherits from `nn.Module`. The network consists of four fully connected layers with 32, 16, 8, and 3 neurons, respectively, with ReLU activation functions applied after the first three layers.
The `forward()` method defines how input data passes through the network to generate predictions.
Finally, the model is initialised using the number of input features and target classes.


```python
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
```


Similar to Keras, we need to specify a loss function and an optimizer before training the PyTorch model. Here, we use cross-entropy loss (`CrossEntropyLoss`) to measure the prediction error and the `Adam` optimizer to update the model parameters, with a learning rate (`lr`) of 0.001.


```python
# loss function and optimiser

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(pytorch_model.parameters(), lr=0.001)
```


The model is trained over 100 epochs, with each epoch involving forward propagation to generate predictions, calculation of the loss using the specified loss function, and backpropagation to compute gradients. The optimizer then updates the model parameters to minimise the loss. The training loss is printed every five epochs to monitor the model's learning progress.


```python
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
```


The model is evaluated using the unseen test dataset by switching to evaluation mode (`eval()`) and disabling gradient computation with `torch.no_grad()`. The model generates predictions, and the predicted classes are obtained by selecting the output with the highest score. Finally, the model's performance is assessed using accuracy and a classification report.


```python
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
print("\nClassification Report:\n", classification_report(y_true, pytorch_y_pred))
```


Run the code in [Jupyter Notebook](../jupyter-notebooks/05-ML-Classification.ipynb) and [Python script](../code-examples/05-ML-Classification.py) to explore the results in more details.



## 7. Comparison of Model Performance


To evaluate and compare the effectiveness of different ML approaches in classifying penguin species, we examine their accuracy scores and confusion matrices. The models explored in the previous sections cover several major categories of ML algorithms:
- Instance-based: k-Nearest Neighbors (KNN).
- Probability-based: Logistic Regression and Naive Bayes.
- Hyperplane-based: Support Vector Machine (SVM).
- Tree-based: Decision Tree, Random Forest, and Gradient Boosting.
- Neural Network-based: Multi-Layer Perceptron (MLP) and Deep Neural Networks (DNN).


To ensure a fair comparison, all models were trained using the same training set and evaluated on the same testing set, with consistent preprocessing applied across all methods.


Performance under the current experimental settings:
- SVM and DNN (Keras) achieved the highest accuracy among the evaluated models, suggesting that it effectively captures patterns and relationships in the Penguins dataset.
- Decision Tree (and Naive Bayes) achieved slightly lower accuracy.
- The remaining models also demonstrated classification capabilities, with differences in accuracy and misclassification patterns reflected in their respective confusion matrices.


:::{figure} ../images/classification/model-accuracy-score.png
:align: center
:width: 80%
:::


:::{figure} ../images/classification/model-confusion-matrix.png
:align: center
:width: 100%
:::


:::{seealso}
- [ML for Scientific Data: From Classical ML to Deep Learning](https://training.naiss.se/course_adverts/2026/ML_scientific_data_December_2026/)
- [Introduction to Deep Learning](https://enccs.github.io/deep-learning-intro/)
:::


:::{keypoints}
- Explain the fundamental concepts of classification, including input features, output labels, and common classification algorithms.
- Preprocess the Penguins dataset by handling missing values and encoding categorical features.
- Implement classification models using representative algorithms, including k-Nearest Neighbors (kNN), Logistic Regression, Naive Bayes, Support Vector Machine (SVM), Decision Tree, Random Forest, Gradient Boosting, Multi-Layer Perceptron (MLP), and Deep Neural Networks (DNN).
- Evaluate and compare model performance using accuracy scores, confusion matrices, and decision boundary visualizations.
:::

