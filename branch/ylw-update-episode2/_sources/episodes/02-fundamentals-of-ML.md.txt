# Fundamentals of Machine Learning


In the previous episode, we explored what ML is and why it matters. We also clarified the relationships between AI, ML, DL, and LLMs, and examined how ML fits into the broader AI landscape. To put this into context, we looked back at the history of AI, including its three major waves of growth and two AI winters. Finally, we explored representative applications of ML across different domains.


In this episode, we will cover several fundamental aspects of ML, including different types of ML, key concepts and terminology, typical ML workflow, and some of the most widely used ML/DL libraries.


:::{objectives}
- Describe the representative types of machine learning (supervised, unsupervised, semi-supervised, reinforcement learning).
- Explain the general workflow of a machine learning project.
- Introduce representative machine learning libraries and discuss their pros and cons.
:::



:::{instructor-note}
- 20 min teaching
- 10 min exercises/discussion
:::



## Types of Machine Learning


Machine learning (ML) can be broadly categorized into three main types depending on how the models learn from input data and the nature of the input data they process.


:::{figure} ../images/fundamentals/ml-three-types.png
:align: center
:width: 80%

*Figure: Three main types of machine learning. Main approaches include classification and regression under the supervised learning and clustering under the unsupervised learning. Reinforcement learning enhance the model performance by interacting with environment. Coloured dots and triangles represent the training data. Yellow stars represent the new data which can be predicted by the trained model. This figure was taken from the paper [Machine Learning Techniques for Personalised Medicine Approaches in Immune-Mediated Chronic Inflammatory Diseases: Applications and Challenges](https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2021.720694/full)*.
:::



### Supervised learning


Suppose we want to build a ML model to determine whether an animal is a cat or a dog based on its physical characteristics including body length, ear shape, tail length, *etc.*.
- To train such a model, we first need a dataset containing examples of both cats and dogs. Each example should include the animal's physical measurements as well as its correct category (cat or dog).
- In this example, the physical measurements are called **features**. They are the input variables that the model uses to learn patterns and make predictions. The animal's category (cat or dog) is called **label**, which represents the correct answer we want the model to learn to predict.
- During training, we provide the model with many examples of animals, including their features and corresponding labels. By examining these examples, the model learns patterns and relationships between physical characteristics and animal categories.
- Once training is complete, we can provide the model with the physical measurements of a new animal that it has never seen before. The model then uses what it has learned to predict whether the animal is a cat or a dog.


This approach is called **supervised learning** because the learning process is guided by labeled examples. The labels act like a teacher, providing the correct answers during training so that the model can learn from its predictions and improve its accuracy.


Supervised learning can be further divided into two major types: classification and regression. The key difference between them is the type of output the model is expected to predict.


:::{figure} ../images/fundamentals/supervised-learning.png
:align: center
:width: 90%
:::


#### Classification

Suppose our task is to predict whether an animal is a cat or a dog based on its physical measurements. In this case, the model's output is one of a set of predefined, discrete categories (also called classes).
This type of supervised learning task is called **classification** because the goal is to classify an input into one or more categories.


Other examples of classification include email spam detection (spam or not spam), medical diagnosis (disease or no disease).


#### Regression


Suppose we want to predict an animal's tail length based on its other physical measurements. In this case, the model's output is a numerical value that can take a continuous range of possible values.
This type of supervised learning task is called **regression** because the goal is to predict a continuous numerical value.


Other examples of regression include house price prediction, emperature forecasting, redicting a person's height based on other physical characteristics.


### Unsupervised learning


In the previous example, we explored supervised learning, where we trained a model using animals' physical measurements (features) together with their corresponding labels (cat or dog). But what if we have a dataset containing physical measurements of many animals, without knowing which ones are cats or dogs? In other words, **we have features, but no labels**.


Can a ML model still learn something useful from this data?
The answer is yes! This is where **unsupervised learning** comes in. Unlike supervised learning, unsupervised learning does not rely on labeled training examples. Instead, the model is given data without predefined labels and tries to **discover hidden patterns, meaningful structures, similarities, or unusual observations within data**.


There are three representative categories of unsupervised learning that we will explore: **dimensionality reduction**, **clustering**, and **anomaly detection**.


:::{figure} ../images/fundamentals/unsupervised-learning.png
:align: center
:width: 90%
:::


#### Dimensionality Reduction


Suppose each animal in dataset is described by 20 different physical measurements, such as body weight, body height, body length, tail length, ear size, fur characteristics, and so on. Working with so many features can make the dataset complicated and difficult to visualize or analyze.
**Dimensionality reduction aims to reduce number of features while preserving as much important information as possible**.


For example, an algorithm might transform the original 20 physical measurements into just two or three new features. We could then visualize the animals in a 2D or 3D space and explore how they are distributed. Interestingly, even though we don't have cat-or-dog labels, animals with similar physical characteristics may appear close to one another in this reduced-dimensional space.


#### Clustering


Suppose we want to discover whether the animals in dataset naturally fall into different groups based on their physical characteristics. This is a clustering task.


**Clustering algorithms group data points based on their similarities**. Animals with similar physical measurements are placed in the same cluster, while animals with substantially different characteristics are placed in different clusters.


For example, an algorithm might discover two major groups:
- **Cluster 1:** Animals that tend to have smaller bodies, shorter tails, and certain ear characteristics.
- **Cluster 2:** Animals that tend to have larger bodies, longer tails, and different ear characteristics.
- These clusters might roughly correspond to cats and dogs, respectively.


:::{note}
Note that we never told the algorithm which animals were cats or dogs. It discovered the groups based entirely on similarities in their physical measurements.

However, clustering does not guarantee that the resulting groups will correspond exactly to cats and dogs. The algorithm only identifies patterns and similarities in the data; interpreting what those groups represent is up to us.
:::


#### Anomaly Detection


Suppose our dataset contains physical measurements of thousands of animals, and most animals have relatively typical characteristics. However, a few animals have unusual combinations of measurements. For example, an animal might have an exceptionally large body but an unusually short tail, or an unusually small body combined with very large ears.


**Anomaly detection aims to identify these unusual observations that differ significantly from the general patterns in dataset**.


These unusual observations could represent:
- Animals with rare or unusual physical characteristics.
- Measurement errors or incorrectly recorded data.
- Animals belonging to a different species that was not considered in the original dataset.


It is important to note that an anomaly is not necessarily an error or an invalid observation. It is simply a data point that deviates from the patterns identified in the majority of the dataset.


### Reinforcement learning


Imagine we want to train a dog to sit when given a command. Initially, the dog does not know what "sit" means, so it may try different actions, such as standing, walking, or sitting. Whenever it performs the desired action, we reward it with a treat or praise. Through repeated attempts and feedback, the dog gradually learns which actions lead to rewards and becomes more likely to sit when it hears the command.

This is the basic idea behind **reinforcement learning** (RL). Rather than learning from labeled examples, **an agent learns by interacting with an environment, taking actions, and receiving rewards or penalties**. Its goal is to learn a strategy (called a policy) that maximizes the total reward over time. In our example, the dog is the agent, its surroundings are the environment, its actions include sitting or standing, and treats represent rewards.


:::{figure} ../images/fundamentals/reinforcement-learning.png
:align: center
:width: 90%
:::


Other representative applications of reinforcement learning include **autonomous driving** and **robotics**, which are important areas of Physical AI.
- For example, an autonomous vehicle can learn to navigate roads, avoid obstacles, and make driving decisions by interacting with a simulated environment and receiving rewards for safe and efficient driving.
- Similarly, robots can learn to walk, grasp objects, and perform complex physical tasks through repeated trials and feedback.



### Other subtypes of ML


In addition to supervised, unsupervised, and reinforcement learning, there are several other important learning paradigms in ML. We continue using our cat-and-dog example to understand three of them.
- **Semi-supervised learning** combines a small amount of labeled data with a large amount of unlabeled data. It is particularly useful when labeling data is expensive or time-consuming. For example, suppose we have 100 animal images labeled as cats or dogs, along with 900 unlabeled animal images. We can use both datasets to train a model that learns to distinguish cats from dogs more effectively.
- **Self-supervised learning** allows a model to generate its own learning signals from unlabeled data, without requiring manually assigned labels. For example, given an animal image, we might hide a portion of the image and train the model to predict the missing part. By repeating this process with many cat and dog images, the model learns useful visual representations that can later be used for cat-and-dog classification.
- **Transfer learning** involves taking a model that has already been trained on a large, general dataset and adapting it to a new, related task. For example, we could start with an image recognition model pretrained on millions of images and fine-tune it using a relatively small dataset of cat and dog images. This can significantly reduce the amount of training data, computational resources, and time required.


These learning paradigms extend the capabilities of machine learning, making it more effective in situations where labeled data, training time, or computational resources are limited.

:::{figure} ../images/fundamentals/other-subtypes-of-ml.png
:align: center
:width: 90%
:::


## ML Workflow and Key Concepts


Now that we have covered different types of ML, we move on to another important topic: **the general workflow of a machine learning project**.

Suppose we want to build a ML model that can distinguish cats from dogs based on their physical characteristics. How should we approach this task? What steps do we need to follow, from the initial idea all the way to a working model?

In general, a ML project involves several key stages: defining the problem and setting up the project, collecting and preparing data, selecting and training a model, evaluating its performance, tuning hyperparameters to improve model's performance, and finally deploying it for real-world use.

Let's walk through these stages one by one, using our cat-and-dog example.


:::{figure} ../images/fundamentals/ml-workflow.png
:align: center
:width: 90%
:::


:::{figure} ../images/fundamentals/ml-workflow2.png
:align: center
:width: 90%
:::


### Step 1: Problem definition and project setup

The first step is to clearly define the problem we want to solve. Going back to our example, the goal is quite straightforward: we want to build a model that can predict whether an animal is a cat or a dog based on its physical measurements.

At this stage, we need to think about a few questions:
- What exactly are we trying to predict?
- What kind of data do we need?
- What should the model produce as its output?
- Is ML an appropriate approach to solve this problem?

Once we understand the problem, we can set up our development environment. This includes choosing a programming language, installing the necessary libraries, deciding whether we need a CPU or GPU, and organizing our project files and folders.

In other words, we first need to know what we want to achieve, and then prepare the tools and environment to get the job done.

| Key Concepts | Short explanation |
| :----------: | :---------------: |
| Problem definition | Clearly describe the problem we want to solve and what we expect <br>the model to achieve. |
| ML task | Identify whether we are dealing with classification, regression, clustering, <br>or another type of task.
| Development environment | The hardware and software setup we use to develop and <br>run a ML project. |
| ML libraries/frameworks | Software tools such as Scikit-learn, PyTorch, and TensorFlow that <br>provide ready-to-use algorithms and functions. |


:::{callout} Recommendations for setting up a ML project
:class: dropdown

**Project Setup** is the process of preparing the computing environment, software tools, and project structure required to develop, train, test, and evaluate a ML model. Key aspects to consider when setting up an ML project include:
- Hardware and computing resources: CPU, RAM, SSD storage, GPU, and access to HPC or cloud computing platforms.
- Software and dependencies: Programming languages (*e.g.*, Python), ML/DL frameworks (*e.g.*, PyTorch, TensorFlow, Scikit-learn), libraries, IDEs, and development tools.
- Data management: Organize raw and processed data, define data sources and storage locations, and consider data quality and access permissions.
- Project structure: Organize source code, notebooks, datasets, trained models, tests, and configuration files into dedicated directories.
- Version control and reproducibility: Use Git, manage software dependencies, record configurations and hyperparameters, and track experiments.
- Documentation and testing: Provide README instructions, document the project setup, and implement basic tests to ensure code quality and reliability.

A typical ML project structure looks like this:
```
  ML_Project/
  ├── data/                 # raw and processed data
  │   ├── raw/              # original, unprocessed data
  │   ├── processed/        # cleaned, preprocessed data
  ├── notebooks/            # jupyter notebooks for EDA & modeling
  ├── src/                  # source code
  │   ├── utils/            # utility functions (*e.g.*, metrics, logging)
  │   ├── preprocessing.py  # data cleaning script  
  │   └── train.py          # model training script
  ├── models/               # trained model files (*e.g.*, .pkl, .h5)
  ├── tests/                # unit and integration tests
  ├── README.md             # project overview and setup instructions
  ├── requirements.txt      # project dependencies
  ├── config.yaml           # configuration file for hyperparameters and paths
```
:::



### Step 2: Data collection and preprocessing


Once we have defined the problem, the next step is to collect the data needed to train our model.


For our cat-and-dog example, we need a dataset containing many cats and dogs, together with their physical measurements, such as body weight, body height, body length, tail length, and ear characteristics. For supervised learning tasks, we also need the correct labels indicating whether each animal is a cat or a dog.


However, collecting data is not enough. Real-world data is often messy. We may have missing measurements, duplicated records, inconsistent formats, or incorrect values. So, before feeding the data into our model, we need to clean and prepare it. This process is called **data preprocessing**. Below are some important preprocessing techniques.


| Concept | Short explanation |
| :-----: | :---------------: |
| Data collection | Gathering relevant data from different sources, such as <br>databases, files, sensors, or APIs. |
| Features | The input variables that describe each animal, such as <br>its weight, height, and tail length. |
| Labels | The correct answers we want the model to predict, in this case, <br>whether an animal is a cat or a dog. |
| Missing values | Data entries that are absent or unavailable, which may need <br>to be removed or filled in. |
| Duplicate records | Repeated data samples that may need to be removed to <br>avoid distorting dataset. |
| Outliers | Data points that are unusually different from most other observations <br>and may need further investigation. |
| Normalization / Scaling | Adjusting numerical features to comparable ranges so that <br>differences in their scales do not negatively affect certain algorithms. |
| Encoding categorical variables | Converting non-numerical values, such as ear shape ("pointed" or <br>"floppy"), into numerical representations that a model can process. |
| Exploratory Data Analysis (EDA) | Exploring and visualizing the dataset to understand its distributions, <br>relationships, patterns, and potential problems. |
| Feature engineering | Selecting existing features or creating new ones that may <br>help the model make better predictions. |


:::{callout} Feature engineering
:class: dropdown

Feature engineering is a crucial step in ML process that involves **transforming raw data into meaningful and informative features to improve model performance**. It consists of several stages, including:
- **feature selection**, which identifies the most relevant features and removes redundant or irrelevant ones;
- **feature extraction**, which derives new features from existing data to capture useful patterns and relationships;
- **feature transformation**, which modifies features through techniques such as normalization, standardization, and encoding to make them more suitable for machine learning algorithms;
- **feature construction**, which creates new features by combining or deriving information from existing variables, and feature evaluation, which assesses the quality and contribution of the selected or generated features to model performance.

All these stages help reduce data complexity, improve model accuracy, minimize overfitting, and enhance the interpretability and efficiency of machine learning models.
:::


### Step 3. Model selection and training


Now that our data is ready, we can move on to choosing and training a ML model. There are many different algorithms available, and our choice depends on the problem we are trying to solve and the type of data we have.


For our cat-and-dog classification task, we could start with relatively simple algorithms, such as logistic regression or decision trees. We could also try more advanced approaches, such as random forests or neural networks.


Once we select an algorithm, we feed training data into it. The model then learns patterns and relationships between input features and their corresponding labels.
For example, it may learn that certain combinations of body weight, body length, and ear characteristics are more commonly associated with cats, while other combinations are more commonly associated with dogs.


The goal of training is to find a model that can make accurate predictions, not only on training data but also on new animals it has never seen before.


| Concept | Short explanation |
| :-----: | :---------------: |
| Model | A mathematical or computational system that learns patterns from data and <br>uses them to make predictions. |
| Algorithm | The learning method used to train a model, such as a decision tree <br>or logistic regression. |
| Model training | The process of feeding training data into an algorithm so that it can <br>learn patterns and relationships. |
| Parameters | Internal values that the model learns from training data, such as <br>weights in a neural network. |
| Hyperparameters | Settings chosen before or during training that control how the model learns, <br>such as learning rate or tree depth. |
| Loss function | A mathematical function that measures how far the model's predictions <br>from the correct answers during training. |
| Optimization | The process of adjusting model parameters to reduce the loss and <br>improve predictions. |


### Step 4. Model evaluation and assessment


After training, we naturally want to know: **How well does our model actually perform**? We need to evaluate the model to see whether it has learned useful patterns and, more importantly, whether it can generalize to new, unseen data.


For our cat-and-dog example, we can use the test dataset to check how many animals the model correctly identifies as cats or dogs. There are several metrics we can use to measure model performance.
- For classification tasks, some common metrics include accuracy, precision, recall, and F1-score.
  - We can also use a confusion matrix to get a more detailed picture of the model's predictions, including how many cats it correctly identifies and how often it confuses cats with dogs.
- For regression tasks, we can use metrics such as Mean Absolute Error (MAE) and Mean Squared Error (MSE), rather than classification accuracy to measure model performance.


| Concept | Short explanation |
| :-----: | :---------------: |
| Model evaluation | Measuring how well a trained model performs on data it has not seen during training. |
| Accuracy | The proportion of all predictions that are correct. |
| Precision | Among all animals predicted to be cats, the proportion that are actually cats. |
| Recall | Among all actual cats, the proportion correctly identified by the model. |
| F1-score | A metric that combines precision and recall into a single score. |
| Confusion matrix | A table showing correct and incorrect predictions for each class. |
| Generalization | The model's ability to perform well on new, previously unseen data. |
| Overfitting | When a model learns the training data too closely, including noise, <br>and performs poorly on new data. |
| Underfitting | When a model is too simple to capture important patterns in the training data. |


### Step 5. Hyperparameter tuning

What if our model does not perform as well as we expected? Can we improve it? One way is through **hyperparameter tuning**.
- **Hyperparameters** are settings that we choose before or during the training process, rather than parameters that the model learns directly from the training data.
  - For example, in a decision tree, we can adjust the maximum depth of the tree. In a neural network, we might experiment with the learning rate or the number of hidden layers.
- By trying different combinations of hyperparameters and comparing their performance, we can find settings that help our model perform better.


| Concept | Short explanation |
| :-----: | :---------------: |
| Hyperparameter tuning | Finding suitable hyperparameter settings to improve model performance. |
| Grid search | Trying all specified combinations of hyperparameter values to <br>find a good configuration. |
| Random search | Trying randomly selected combinations of hyperparameter values. |
| Cross-validation | Repeatedly training and validating a model on different subsets of <br>the training data to obtain a more reliable performance estimate. |


:::{note}
In practice, model selection, evaluation, and hyperparameter tuning are often performed iteratively. Different algorithms may be tested, their hyperparameters adjusted, and their performance evaluated to progressively improve the model.

If necessary, we may also revisit earlier stages, such as data preprocessing and feature engineering, to further refine the input data and enhance model performance.
:::


### Step 6. Model deployment, monitoring, and improvement

Finally, once we are satisfied with model's performance, we can move on to deployment. **Model deployment** means making the trained model available for real-world use. For example, we could integrate our cat-and-dog classifier into a web application where users provide an animal's physical measurements (or an animal image), and the model returns a prediction: cat or dog.


Once deployed, the model can receive new inputs and make predictions. This process is often called **inference**. But our work does not stop once the model is deployed. We also need to monitor its performance over time. In real-world situations, new data may differ from the data used during training, and model's predictions may become less accurate. When this happens, we may need to collect new data, retrain the model, or adjust its settings to maintain good performance. Therefore, **ML is not necessarily a one-time process**. It is often an ongoing cycle of training, evaluating, deploying, monitoring, and improving the model.

| Concept | Short explanation |
| :-----: | :---------------: |
| Model deployment | Making a trained model available in a real-world application or <br>production environment. |
| Inference / Prediction | Using a trained model to generate predictions for new, previously unseen data. |
| Model monitoring | Continuously tracking a deployed model's performance and reliability. |
| Data drift | When the characteristics or distribution of incoming data change <br>over time compared with the training data. |
| Model retraining | Training the model again using new or updated data to maintain <br>or improve its performance. |
| Model improvement | Updating the model, its data, or its configuration <br>to improve its performance over time. |


## ML Libraries


Python has a rich ecosystem of open-source libraries supporting the entire ML (DL) workflow, covering data processing, training, evaluation, and model development. The following are some of the most widely used libraries:
- **NumPy and pandas**: Fundamental tools for numerical computing and data manipulation. NumPy provides efficient multidimensional arrays and mathematical operations, while pandas supports data cleaning, transformation, and analysis.
- **SciPy**: Provides scientific and numerical computing tools, including optimization, statistical functions, and signal processing.
- **Scikit-learn**: A comprehensive library for classical ML, supporting classification, regression, clustering, dimensionality reduction, preprocessing, and model evaluation.
- **PyTorch and TensorFlow**: Popular deep learning frameworks for building and training neural networks. Both support GPU acceleration and applications such as computer vision and natural language processing.
    - **Keras:** A high-level API for developing neural networks with a simple and user-friendly interface, commonly used with TensorFlow.
- **XGBoost, LightGBM, and CatBoost**: High-performance gradient boosting libraries, particularly effective for structured and tabular data.
- **Hugging Face Transformers**: Provides access to pretrained transformer models for NLP, CV, and generative AI.
- **JAX**: Supports high-performance numerical computing, automatic differentiation, and accelerated ML research.


:::{note}
It should be noted that the choice of libraries depends on the problem being addressed, the type of data, computational requirements, and project objectives. In practice, multiple libraries are often combined within a single ML (DL) project, with each serving a specific purpose.
:::



The following table summarizes the main categories of Python libraries in data science and ML/DL applications, along with representative packages and their applications.


| Task category | Representative libraries and frameworks |
| :-----------: | :-------------------------------------: |
| Data preprocessing and manipulation | [NumPy](https://numpy.org), [pandas](https://pandas.pydata.org), [SciPy](https://scipy.org), [Polars](https://docs.pola.rs) |
| Data visualization and exploratory data analysis (EDA) | [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/), [Plotly](https://plotly.com/python/), [Bokeh](https://bokeh.org/), [Altair](https://altair-viz.github.io/index.html) |
| Feature engineering and selection | [Scikit-learn](https://scikit-learn.org/stable/), [Feature-engine](https://feature-engine.trainindata.com/en/latest/), [Featuretools](https://docs.featuretools.com/en/v0.16.0/index.html) |
| Classical ML | [Scikit-learn](https://scikit-learn.org/stable/), [XGBoost](https://xgboost.readthedocs.io/en/stable/#), [LightGBM](https://lightgbm.readthedocs.io/en/stable/), [CatBoost](https://catboost.ai/docs/en/), [Statsmodels](https://www.statsmodels.org/stable/index.html), [HDBSCAN](https://hdbscan.readthedocs.io/en/latest/index.html), [MLxtend](https://rasbt.github.io/mlxtend/) |
| Statistical and Bayesian modeling | [Statsmodels](https://www.statsmodels.org/stable/index.html), [SciPy](https://scipy.org), [PyMC](https://www.pymc.io/index.html) |
| Model interpretation and explainability | [SHAP (SHapley Additive exPlanations)](https://shap.readthedocs.io/en/latest/), [LIME (Local Interpretable Model-agnostic Explanation)](https://github.com/marcotcr/lime), [InterpretML](https://interpret.ml/docs/index.html) |
| Hyperparameter optimization and AutoML | [Optuna](https://optuna.readthedocs.io/en/stable/), [Hyperopt](https://hyperopt.github.io/hyperopt/), [Auto-sklearn](https://automl.github.io/auto-sklearn/master/#), [TPOT](https://epistasislab.github.io/tpot/latest/), [FLAML](https://microsoft.github.io/FLAML/) |
| Reinforcement learning | [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/), [Gymnasium](https://gymnasium.farama.org/index.html), [RLlib](https://docs.ray.io/en/latest/rllib/index.html) |
| | |
| DL frameworks | [PyTorch](https://pytorch.org), [TensorFlow](https://www.tensorflow.org), [Keras](https://keras.io), [fast.ai](https://www.fast.ai), [JAX](https://docs.jax.dev/en/latest/), [Flax](https://flax.readthedocs.io/en/stable/), [PaddlePaddle](https://www.paddlepaddle.org.cn/en/) |
| Computer vision and image processing | [OpenCV](https://opencv.org), [Pillow](https://pillow.readthedocs.io/en/stable/), [scikit-image](https://scikit-image.org/), [torchvision](https://scikit-image.org/), [timm](https://timm.fast.ai/), [Albumentations](https://albumentations.ai/) |
| Object detection and image segmentation | [Ultralytics (YOLO)](https://docs.ultralytics.com), [Detectron2](https://github.com/facebookresearch/detectron2), [MMDetection](https://github.com/open-mmlab/mmdetection), [MONAI](https://github.com/project-monai/monai) |
| Natural Language Processing (NLP) | [NLTK](https://www.nltk.org), [spaCy](https://spacy.io), [Gensim](https://github.com/piskvorky/gensim), [Hugging Face Transformers](https://huggingface.co/docs/transformers/en/index), [Sentence Transformers](https://sbert.net) |
| Time-series analysis and forecasting | [Statsmodels](https://www.statsmodels.org/stable/index.html), [sktime](https://github.com/sktime/sktime), [Darts](https://unit8co.github.io/darts/examples.html), [Prophet](https://github.com/meta/prophet) |
| Audio and speech processing | [librosa](https://librosa.org/doc/latest/index.html), [torchaudio](https://docs.pytorch.org/audio/stable/index.html), [SpeechBrain](https://github.com/speechbrain/speechbrain) |



:::{keypoints}
- Representative types of machine learning include supervised learning, unsupervised learning, semi-supervised, reinforcement learning, and the other subtypes.
Supervised and unsupervised learnings with specific tasks will be covered in this workshop.
- The general workflow of a machine learning project include identification of problems, data collection, data preprocessing and processing, training and evaluating model performance, and fine-tuning model hyperparameters, and finally depolyment.
- Representative machine learning libraries include Scikit-learn, Keras, TensorFlow, PyTorch, *etc.*.
:::

