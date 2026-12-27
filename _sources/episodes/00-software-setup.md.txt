# Setting Up Programming Environment


This episode explains how to set up a Python programming environment for the **Practical Machine Learning** course.
- We provide two installation options for users of macOS and Windows 10/11, allowing you to choose the approach that best suits your needs and preferences.
- Alternatively, if you prefer not to install Python or configure a local environment, you can use [Google Colab](https://colab.research.google.com/) to run the course notebooks directly in your web browser.


## 1. Using a Personal Computer


The instructions below are primarily intended for macOS and Windows 10/11 users and provide two installation options: **Conda/Miniforge**, recommended for those who want an environment manager to handle Python versions and packages, and **Python** + **pip**, recommended for those who already have Python installed or prefer the standard Python package management workflow. Both approaches install the same libraries and support running the course's Jupyter notebooks.


### 1.1 Using conda/miniforge


If you prefer to use Conda, you can install Miniforge or Anaconda to manage Python installations, programming environments, and packages required for this course. Conda allows you to create isolated programming environments, making it easier to manage dependencies and avoid conflicts between different projects or courses.

This approach is suitable for both Windows and macOS users. The main difference between the two operating systems is how the Conda terminal is accessed and how the programming environment is activated. Once the environment is activated, the package installation commands are the same on both platforms.


#### Installing miniforge


If you already have a preferred way to manage Python versions and libraries, you can stick to that. Otherwise, we recommend you to install Python3 and all required libraries using [Miniforge](https://conda-forge.org/download/), a free minimal installer for the package, dependency, and environment manager [Conda](https://docs.conda.io/en/latest/index.html).
- Please follow the [installation instructions](https://conda-forge.org/download/) to install Miniforge.
- After installation, verify that Conda is installed correctly by running:
```console
$ conda --version
# Example output: conda 24.11.2
```


#### Configuring programming environment


With Conda installed, open the **Anaconda Prompt** and run the commands below to create a Python environment named `practical_machine_learning`, activate it, and install the required packages and libraries.

```console
$ conda create -n practical_machine_learning python=3.11 -y

$ conda activate practical_machine_learning

$ conda install -y -c conda-forge numpy pandas scipy matplotlib seaborn scikit-learn keras tensorflow umap-learn jupyter jupyterlab

$ conda install -y pytorch cpuonly -c pytorch
```

#### Verifying programming environment


Once the programming environment has been set up, open a new **Anaconda Prompt** (or terminal). Before running the course examples, activate the programming environment and execute the Python verification script [verify_environment.py]() to check that all required packages have been installed correctly and that the environment is working as expected.

```console
$ conda activate practical_machine_learning
$ python verify-environment.py
```


You should see output similar to the figure below. Note that the exact package versions may vary depending on when the packages were installed.


:::{figure} ../env/verify-environment.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


If the script runs without errors and all required packages are successfully verified, your programming environment is correctly configured and ready for use.


:::{warning}

Remember to activate your programming environment before running any code examples. This ensures that the correct Python version and all required packages are available. If you forget to activate the environment, you may encounter errors or issues with missing packages.
:::


### 1.2 Installing Python packages using pip


If you prefer not to use Conda, you can install Python directly and use **pip** to manage the packages required for this course. Python includes a built-in module called `venv`, which allows you to create isolated programming environments for individual projects or courses.


This approach is suitable for both Windows and macOS users. The main difference between the two operating systems is how Python is invoked and how the programming environment is activated.


#### Install Python 3.11


First, install Python 3.11 on your computer.
- Windows users:
	- Visit the [official Python downloads page](https://www.python.org/downloads/windows/).
	- Download the Python 3.11 installer (64-bit).
	- Run the installer.
	- Make sure to select **Add python.exe to PATH** during installation.
	- Complete the installation.
	- Open PowerShell or Command Prompt and verify installation: `py --version`.
		- You should see a Python 3.11 version number.
- macOS users:
	- Visit the [official Python downloads page](https://www.python.org/downloads/macos/).
	- Download the Python 3.11 installer for macOS.
	- Open the downloaded .pkg file and follow the installation instructions.
	- Open Terminal and verify the installation: `python3.11 --version`
		- You should see a Python 3.11 version number.


#### Creating a dedicated Python environment


We recommend creating a separate programming environment for this course. This keeps the required packages isolated from other Python projects on your computer and helps avoid dependency conflicts.

First, create a directory for the course:
```console
$ mkdir practical-machine-learning

$ cd practical-machine-learning
```

Create a virtual environment named `.venv`.
- Windows users (PowerShell or Command Prompt): `py -3.11 -m venv .venv`
- macOS users (Terminal): `python3.11 -m venv .venv`

This creates a `.venv` directory containing an independent Python installation and the tools needed to manage packages for the course.


#### Activating Python environment

Before installing packages, activate the newly created environment.
- Windows users (PowerShell): `.venv\Scripts\Activate.ps1`
	- If PowerShell prevents script execution, you can temporarily allow activation scripts in the current terminal session:
		- `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
		- Then activate the environment again.
	- Alternatively, in Command Prompt, use: `$ .venv\Scripts\activate.bat`
- macOS users: `$ source .venv/bin/activate`

After activation, you should see (`.venv`) at the beginning of your terminal prompt. This indicates that the course environment is active.


#### Installing required Python packages

First, upgrade pip to the latest available version:
```console
$ python -m pip install --upgrade pip`
```

Next, install packages and libraries required for the course:
```console
$ python -m pip install numpy pandas scipy matplotlib seaborn scikit-learn keras tensorflow umap-learn jupyter jupyterlab`
```

Install PyTorch and its associated packages:
```console
$ python -m pip install torch
```

These commands work on both Windows and macOS. The appropriate compatible package distributions are selected by pip.


:::{note}

Note: The PyTorch command installs the standard pip distribution.
- On Apple Silicon Macs, PyTorch can also use Apple's Metal Performance Shaders (MPS) backend when supported.
- On Windows, the default installation is configured for CPU execution.
	- If your computer has a compatible NVIDIA GPU, follow the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/) to install a CUDA-enabled version for GPU acceleration.
:::


#### Verifying Python environment

After installing all the packages, run the Python verification script [verify_environment.py]() to check that the required packages are installed and can be imported successfully.

Run `python verify-environment.py`, and you should see output similar to the figure above.


## 2. Using Google Colab


You can also run all the code examples in tutorials using [Google Colab](https://colab.research.google.com/), a free cloud-based platform that provides Jupyter Notebook environments with preinstalled ML libraries.


### 2.1 Opening jupyter notebooks in Google Colab


Go to the [Google Colab website](https://colab.research.google.com/notebooks/intro.ipynb), click **File** → **Open notebook**, and a pop-up window will appear.

Select **GitHub** from the left-hand menu and search for **ENCCS/**. You should see the relevant Jupyter notebooks in the **ENCCS/practical-machine-learning** repository.

Refer to the figure below for a visual guide.

Open the Jupyter notebook you want to use. Before running any code cells, select **File** → **Save a copy in Drive** to save your own copy to Google Drive.


:::{figure} ../env/search-notebooks-in-google-colab.png
:align: center
:width: 80%
:::
<div style="margin-bottom: 2em;"></div>


### 2.2 Connecting to a hosted runtime


In Google Colab, go to the top-right corner and click **Connect** to link your notebook to a Google-hosted runtime environment.
If you need GPU or TPU acceleration, select **Runtime** → **Change runtime type**, then choose the desired hardware accelerator.


### 2.3 Run the code


After connecting, follow the instructions inside the Jupyter Notebooks.
You can run each cell individually by pressing **Shift** + **Enter**, or execute the entire notebook using **Runtime** → **Run all**.

