📊 Hydrological Distribution Classification with Machine Learning

This project applies Machine Learning to assist in hydrological frequency analysis, automatically identifying which statistical distribution best fits a dataset of river flow records.

The model learns from previously classified datasets and predicts the most appropriate probability distribution for new hydrological data.

🌊 Problem Context

In hydrology, frequency analysis of extreme flows is commonly used to estimate flows associated with return periods (e.g., 10, 50, 100 years).

Several probability distributions are commonly applied:

Gumbel

Exponential

Lognormal

Pearson Type III

LogPearson Type III

Generalized Extreme Value (GEV)

Traditionally, the selection of the best distribution is performed by visual inspection and statistical analysis, comparing empirical data with theoretical curves.

This process can be time-consuming and subjective, especially when analyzing large numbers of stations.

This project uses Supervised Machine Learning to automate this step.

🧠 Machine Learning Approach

The problem is formulated as a classification task:

Input:
Hydrological flow data (time series).

Feature Extraction:
Statistical distributions are fitted to the data and their values for predefined return periods are calculated.

Output:
A predicted category representing the best-fitting distribution.

Example:

Category	Distribution
1	Gumbel
2	Exponential
3	Lognormal
4	Pearson III
5	LogPearson III
6	GEV

The classification model used:

Random Forest Classifier

Random Forest is suitable because it:

Handles nonlinear relationships

Works well with tabular data

Is robust to noise

Requires minimal feature scaling

📂 Dataset

The project uses multiple Excel files containing daily river flow records.

Each file contains:

Flow values

Date information

A manually assigned best distribution category

Example structure:

Date	Flow
01/01/1980	6020
02/01/1980	5980
...	...

Additionally, each dataset contains a label indicating the correct distribution.

⚙️ Feature Engineering

For each dataset:

Flow data is extracted.

Log transformations are computed.

L-moments and statistical parameters are estimated.

The following distributions are fitted:

Gumbel

Exponential

Lognormal

Pearson III

LogPearson III

GEV

Flow values are computed for several return periods (TR):

[1.02, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10,
 15, 20, 25, 30, 50, 100, 200, 500, 1000, 5000, 10000]

These values form the feature set used for training the model.

📈 Example Frequency Analysis

The model replicates the traditional hydrological workflow:

empirical plotting positions

fitted theoretical distributions

comparison of curves

Example:

Empirical points compared to fitted distributions:

Exponential

Gumbel

Lognormal

Pearson III

LogPearson III

GEV

The ML model learns patterns from these relationships.

🛠️ Technologies Used

Main libraries used:

Python

pandas

numpy

scikit-learn

scipy

lmoments3

Machine Learning:

Random Forest Classifier

Statistical Modeling:

scipy.stats

lmoments3

📦 Installation

Clone the repository:

git clone https://github.com/your-username/hydrology-ml-distribution.git
cd hydrology-ml-distribution

Install dependencies:

pip install -r requirements.txt
📄 Requirements

Example requirements.txt:

pandas
numpy
scikit-learn
scipy
lmoments3
openpyxl
▶️ Running the Project

Update the dataset path in the script:

path = "data/*.xlsx"

Then run:

python main.py

The script will:

Load all datasets

Extract statistical features

Train the machine learning model

Evaluate the results

Example output:

precision    recall  f1-score   support

1.0       0.41      0.41      0.41
2.0       0.31      0.36      0.34
3.0       0.52      0.42      0.46
...
📊 Model Evaluation

Metrics used:

Accuracy

Precision

Recall

F1-score

These metrics evaluate how well the model predicts the correct distribution category.

🚀 Future Improvements

Possible improvements include:

Adding more statistical features

Using additional ML models (XGBoost, LightGBM)

Implementing automatic distribution fitting metrics

Building a web interface for hydrological analysis

Integrating GIS datasets

👨‍💻 Author

Guilherme Aranha

Engineering + Data Science applications for hydrology and infrastructure analysis.