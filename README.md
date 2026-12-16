# ft_linear_regression

## Introduction

**ft_linear_regression** is a machine learning project developed as part of the 42 curriculum.

The objective is to implement a simple linear regression algorithm from scratch using Python, in order to predict a car's price based on its mileage.

The model is trained using **Gradient Descent**, an optimization algorithm that iteratively adjusts the model parameters to minimize prediction errors.

This project provides an introduction to fundamental machine learning concepts, including data normalization, model training, optimization and performance evaluation.

## Project Objectives

The goal is to build a linear regression model capable of estimating a car's price based on its mileage.

The hypothesis function is:

```
estimatePrice(mileage) = θ0 + (θ1 ∗ mileage)
```

Where:

- `km` represents the car's mileage.
- `θ0` is the intercept.
- `θ1` is the slope of the regression line.

The model initially starts with both parameters set to zero. They are progressively updated during the training process using Gradient Descent.

## Technologies

- **Python** – Main programming language.
- **Pandas** – CSV data loading and dataset manipulation.
- **NumPy** – Numerical operations and data visualization support.
- **Matplotlib** – Plotting the dataset and regression line.

The regression algorithm and Gradient Descent calculations are implemented manually, without relying on pre-built linear regression functions such as `numpy.polyfit`.

## How It Works

### 1. Data Loading

The training program reads a CSV dataset containing car mileage and corresponding prices.

Expected dataset structure:

| km | price |
|---:|---:|
| 240000 | 3650 |
| 139800 | 3800 |
| 150500 | 4400 |
| 185530 | 4450 |

The program also handles common file loading errors, such as missing files, invalid CSV formats and permission issues.

### 2. Data Normalization

Before training, the mileage and price values are normalized using **Min-Max Normalization**.

The normalization formula is:

\[
x_{norm} = \frac{x-x_{min}}{x_{max}-x_{min}}
\]

This transforms the values into a range between 0 and 1.

Normalization helps Gradient Descent converge more consistently by reducing the difference in scale between mileage and price.

### 3. Gradient Descent

The model uses Gradient Descent to find the optimal values of `θ0` and `θ1`.

At each iteration, the algorithm calculates the prediction error for every training example:

\[
error_i = estimatePrice(km_i)-price_i
\]

The gradients are calculated using:

\[
gradient_{\theta_0} = \frac{1}{m}\sum_{i=0}^{m-1} error_i
\]

\[
gradient_{\theta_1} = \frac{1}{m}\sum_{i=0}^{m-1} error_i \times km_i
\]

The parameters are then updated:

\[
\theta_0 = \theta_0 - \alpha \times gradient_{\theta_0}
\]

\[
\theta_1 = \theta_1 - \alpha \times gradient_{\theta_1}
\]

Where:

- `m` is the number of training examples.
- `α` is the learning rate.
- `θ0` and `θ1` are the model parameters.

The training process runs for **10,000 iterations**, using a learning rate of `0.01`.

Both parameters are updated at each iteration using the gradients calculated from the same previous parameter values.

### 4. Parameter Conversion

Since the model is trained using normalized data, the resulting parameters must be converted back to the original mileage and price scales.

This allows the final model to make predictions using actual mileage values and return estimated prices in the original dataset's units.

### 5. Model Evaluation

The model's performance is evaluated using the **coefficient of determination (R²)**.

\[
R^2 = 1 - \frac{SS_{res}}{SS_{tot}}
\]

Where:

- `SS_res` represents the sum of squared prediction errors.
- `SS_tot` represents the total sum of squared differences from the mean price.

An R² value closer to 1 indicates that the model explains a larger proportion of the price variation in the training dataset.

### 6. Data Visualization

Matplotlib is used to display:

- The original dataset as a scatter plot.
- The regression line calculated by the trained model.

This visualization makes it possible to compare the model's predictions with the actual data.

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd ft_linear_regression
```

Install the required dependencies:

```bash
pip install pandas numpy matplotlib
```

## Usage

Place the training dataset in the project directory under the name `data.csv`.

The dataset must contain two columns:

- `km`: car mileage.
- `price`: corresponding car price.

Run the training program:

```bash
python3 <training_script>.py
```

After training, the program:

1. Calculates the regression parameters.
2. Converts them back to the original data scale.
3. Evaluates the model using R².
4. Displays the regression graph.
5. Saves the trained parameters in `result.txt`.

The resulting file contains:

```text
theta0
theta1
```

These parameters can then be used by the prediction program to estimate a car's price for a given mileage.

## Skills Developed

Through this project, I gained practical experience in:

- Understanding and implementing a fundamental machine learning algorithm.
- Applying Gradient Descent to optimize model parameters.
- Working with mathematical formulas and numerical computations.
- Normalizing datasets before training.
- Evaluating model performance using statistical metrics.
- Loading and processing CSV datasets with Python.
- Visualizing data and regression results.
- Handling file operations and common exceptions.

## Possible Improvements

Potential improvements include:

- Implementing a configurable learning rate and number of iterations.
- Adding input validation and handling edge cases in the dataset.
- Comparing different normalization techniques.
- Monitoring the evolution of the training error.
- Improving the prediction program with additional input validation.
