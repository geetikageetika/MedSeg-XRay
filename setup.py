from setuptools import setup, find_packages

setup(
    name="medseg_xray",
    version="0.1.0",
    author="Dr. Geetika Srivastava",
    author_email="geetika@rmlau.ac.in",
    description="Chest X-Ray Pathology Detection & Segmentation with U-Net, Attention U-Net, and DenseNet-121",
    long_description=open("README.md").read() if open("README.md") else "",
    long_description_content_type="text/markdown",
    url="https://github.com/geetika-srivastava/MedSeg-XRay",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.22.0",
        "opencv-python>=4.5.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.5.0",
        "onnx>=1.12.0",
        "onnxruntime>=1.12.0",
        "albumentations>=1.3.0",
        "pandas>=1.4.0",
        "pyyaml>=6.0"
    ],
)
