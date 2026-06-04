# MLB Batted Ball Outcome Prediction

## Project Status
This project is an early machine learning project focused on predicting MLB batted-ball outcomes using Statcast data.

The current version is built in a Jupyter Notebook and uses Python, pandas, scikit-learn, and XGBoost to classify batted-ball results.

## Overview
This project uses MLB Statcast data to predict the outcome of a batted ball. The model classifies outcomes into five categories:

| Class | Outcome |
|---:|---|
| 0 | Out |
| 1 | Single |
| 2 | Double |
| 3 | Triple |
| 4 | Home Run |

The goal is to explore whether pitch-level, contact-quality, and batted-ball features can be used to predict the result of a ball put in play.

## Dataset
The notebook uses Statcast data from the 2025 MLB season.

The raw dataset is not included in this repository because of file size. The notebook expects the data to be stored locally at:

```text
data/statcast_2025_season.csv
```

The data can be collected using the `pybaseball` package:

```python
from pybaseball import statcast

df = statcast("2025-03-20", "2025-09-29")
df.to_csv("data/statcast_2025_season.csv", index=False)
```

## Data Cleaning
The original Statcast dataset contains over 700,000 pitch-level records and more than 100 features.

For this project, I filtered the dataset to batted-ball outcomes such as:

- Field outs
- Singles
- Doubles
- Triples
- Home runs
- Force outs
- Double plays
- Sacrifice flies
- Fielders choices
- Fielding errors

The target variable was created by mapping events into five outcome classes:

```python
def outcome(event):
    if event == "single":
        return 1
    if event == "double":
        return 2
    if event == "triple":
        return 3
    if event == "home_run":
        return 4
    else:
        return 0
```

## Features Used
The model uses a mix of pitch, count, location, and batted-ball features, including:

- Pitch type
- Release speed
- Release position
- Strike zone location
- Batter handedness
- Pitcher handedness
- Balls and strikes
- Outs
- Inning
- Plate location
- Hit location
- Launch speed
- Launch angle
- Hit distance
- Hit coordinates
- Pitch movement
- Spin rate
- Pitch number

Categorical features such as `pitch_type`, `stand`, and `p_throws` were one-hot encoded before training.

## Model
The current model uses an XGBoost multi-class classifier.

```python
XGBClassifier(
    num_class=5,
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    eval_metric="mlogloss"
)
```

The data was split into training and testing sets using an 80/20 split.

## Results
The model achieved an overall accuracy of:

```text
Accuracy: 0.9207
```

### Classification Performance

| Outcome | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Out | 0.93 | 0.99 | 0.96 |
| Single | 0.91 | 0.81 | 0.85 |
| Double | 0.78 | 0.62 | 0.69 |
| Triple | 0.75 | 0.05 | 0.09 |
| Home Run | 0.98 | 0.99 | 0.99 |

The model performs strongest on common outcomes such as outs, singles, and home runs. It performs weaker on triples because triples are rare in the dataset, creating a class imbalance problem.

## Feature Importance
The most important features in the current model include:

1. Hit location
2. Launch angle
3. Hit distance
4. Hit coordinate X
5. Hit coordinate Y
6. Launch speed
7. Batter handedness
8. Strike count
9. Pitch type
10. Effective speed

These results make sense because batted-ball outcomes are heavily influenced by contact quality, direction, distance, and launch angle.

## Important Note
This project currently uses post-contact batted-ball features such as launch speed, launch angle, hit distance, and hit coordinates.

Because of this, the current version should be understood as a **batted-ball outcome classification model**, not a true pre-pitch hit prediction model.

A future version could remove post-contact features and focus only on pre-pitch information such as batter, pitcher, pitch type, count, handedness, inning, base state, and game context.

## Tools Used
- Python
- pandas
- scikit-learn
- XGBoost
- pybaseball
- Jupyter Notebook
- Statcast data

## Project Files
```text
MLB_Batted_Ball_Prediction.ipynb
README.md
requirements.txt
```

## How to Run
1. Clone the repository.

```bash
git clone https://github.com/Joeescobar87/mlb-batted-ball-prediction.git
cd mlb-batted-ball-prediction
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Create a `data` folder.

```bash
mkdir data
```

4. Add the Statcast CSV file to:

```text
data/statcast_2025_season.csv
```

5. Open the notebook.

```bash
jupyter notebook MLB_Batted_Ball_Prediction.ipynb
```

## Future Improvements
- Add a cleaner data pipeline using separate Python scripts
- Add visualizations for class distribution, confusion matrix, and feature importance
- Handle class imbalance for rare outcomes such as triples
- Compare XGBoost with Random Forest, Logistic Regression, and baseline models
- Create a true pre-pitch hit probability model
- Add player and pitcher historical performance features
- Add a simple dashboard or Streamlit app
- Save and reload the trained model for future predictions

## Summary
This project demonstrates an early machine learning workflow for MLB batted-ball outcome prediction. It includes data cleaning, feature engineering, one-hot encoding, model training, evaluation, and feature importance analysis using real Statcast data.
