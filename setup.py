from setuptools import setup, find_packages

setup(
    name="vigil",
    version="0.1.0",
    packages=find_packages(include=["vigil", "vigil.*"]),
    install_requires=[
        "numpy",
        "pandas",
        "streamlit",
        "lightgbm",
        "plotly",
    ],
    python_requires=">=3.9",
)
