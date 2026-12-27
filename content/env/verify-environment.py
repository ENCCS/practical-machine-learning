import importlib
import sys
import subprocess

# Package names and their corresponding import names
packages = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "scikit-learn": "sklearn",
    "keras": "keras",
    "tensorflow": "tensorflow",
    "umap-learn": "umap",
    "jupyter": "jupyter",
    "jupyterlab": "jupyterlab",
    "pytorch": "torch",
}

print("=" * 65)
print("PRACTICAL MACHINE LEARNING - ENVIRONMENT VERIFICATION")
print("=" * 65)

print(f"\nPython version: {sys.version.split()[0]}")
print(f"Python executable: {sys.executable}\n")

installed = []
missing = []

for package, module_name in packages.items():
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, "__version__", "Version unavailable")

        print(f"[OK]      {package:<15} Version: {version}")
        installed.append(package)

    except Exception as error:
        print(f"[FAILED]  {package:<15} Error: {error}")
        missing.append(package)

print("\n" + "=" * 65)
print(f"Installed packages: {len(installed)}/{len(packages)}")
print(f"Missing packages:   {len(missing)}/{len(packages)}")

if missing:
    print("\nPackages requiring attention:")
    for package in missing:
        print(f"  - {package}")
else:
    print("\nAll required packages imported successfully!")

print("=" * 65)

# Additional PyTorch CPU/GPU check
try:
    import torch

    print("\nPYTORCH DEVICE CHECK")
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0))
    else:
        print("Running with CPU support.")

    # Test a simple tensor computation
    x = torch.rand(3, 3)
    y = torch.matmul(x, x)

    print("Tensor computation: SUCCESS")

except Exception as error:
    print("PyTorch test failed:", error)

# Additional TensorFlow check
try:
    import tensorflow as tf

    print("\nTENSORFLOW DEVICE CHECK")
    print("TensorFlow version:", tf.__version__)
    print("Available devices:", tf.config.list_physical_devices())

except Exception as error:
    print("TensorFlow test failed:", error)

print("\nEnvironment verification completed.")

