from importlib.metadata import version

packages = [
    "fastapi", "uvicorn", "pydantic",
    "pandas", "numpy",
    "xgboost", "scikit-learn", "joblib",
]

with open("requirements-api.txt", "w") as f:
    for p in packages:
        f.write(f"{p}=={version(p)}\n")

print(open("requirements-api.txt").read())