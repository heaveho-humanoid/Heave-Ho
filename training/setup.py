from pathlib import Path

from setuptools import find_packages, setup

requirements = [
    line.strip() for line in (Path(__file__).parent / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.startswith("#")
]

setup(
    name="active_adaptation",
    author="btx0424@SUSTech,Haoyang Weng",
    keywords=["robotics", "rl"],
    packages=find_packages("."),
    install_requires=requirements,
)
