from setuptools import setup, find_packages


def parse_requirements(filename):
    with open(filename, "r") as f:
        return f.read().splitlines()


setup(
    name="covrag",
    version="0.1.0",
    description="Coverage-based retrieval for camera-conditioned video generation",
    python_requires=">=3.10,<3.11",
    packages=find_packages(),
    install_requires=parse_requirements("./requirements.txt"),
)
