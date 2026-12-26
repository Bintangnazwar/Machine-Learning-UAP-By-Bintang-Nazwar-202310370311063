
LIST OF FINALE EXAM PROJECT - MACHINE LEARNING 2026

100%
F46

Prediksi Produksi dan Analisis Keselamatan Kerja Pertambangan Menggunakan Machine Learning
 
 
 	
Prediksi Produksi dan Analisis Keselamatan Kerja Pertambangan Menggunakan Machine Learning
Turn on screen reader support

To enable screen reader support, press Ctrl+Alt+Z To learn about keyboard shortcuts, press Ctrl+slashBanner hidden

## Table of Contents

1. [Project Overview](#project-overview)
2. [Academic Context](#academic-context)
3. [Project Highlights](#project-highlights)
4. [Dataset](#dataset)
5. [Data Preprocessing](#data-preprocessing)
6. [Model Architecture](#model-architecture)
7. [Model Training](#model-training)
8. [Performance Comparison](#performance-comparison)
9. [Results and Analysis](#results-and-analysis)
10. [Visualization and Evaluation](#visualization-and-evaluation)
11. [Dashboard Features](#dashboard-features)
12. [Installation and Requirements](#installation-and-requirements)
13. [How to Run Locally](#how-to-run-locally)
14. [Live Demo](#live-demo)
15. [Project Structure](#project-structure)
16. [Technologies Used](#technologies-used)
17. [Future Improvements](#future-improvements)
18. [References](#references)
19. [Contributors](#contributors)
20. [License](#license)
21. [Contact](#contact)

## Overview

This project is developed as part of the Final Project (Ujian Akhir Praktikum/UAP) for the Machine Learning course at the Informatics Engineering Study Program, Universitas Muhammadiyah Malang.

The project focuses on implementing Machine Learning concepts through a web-based application built with **Python** and **Streamlit**. It provides an interactive interface that allows users to access the implemented machine learning functionality, explore results, and understand how machine learning can be applied to data-driven problems.

The application is designed to make the machine learning process more accessible through a simple and user-friendly dashboard. Instead of interacting directly with source code, users can access the system through a web browser.

**Live Application:**  
[Open Machine Learning UAP Dashboard][(https://machine-learning-uap-by-bintang-nazwar-202310370311063-n2dujg8.streamlit.app/)

### Project Information

| Information | Details |
|---|---|
| Project Name | Machine Learning UAP |
| Developer | Bintang Nazwar |
| Student ID | 202310370311063 |
| Study Program | Informatics Engineering |
| University | Universitas Muhammadiyah Malang |
| Course | Machine Learning |
| Application Framework | Streamlit |
| Programming Language | Python |

## Dataset

The **Mining Data Intelligence System (MDIS)** uses a comprehensive mining operational dataset stored in an Excel workbook named `MDIS_DATA.xlsx`. The dataset contains **50,050 records** distributed across 11 data categories covering mining production, equipment performance, occupational health and safety (K3), environmental monitoring, human resources, and financial operations.

The dataset is designed to support integrated mining data analysis, operational monitoring, performance evaluation, and machine learning implementation.

### Dataset Overview

| No. | Dataset Category | Records | Features |
|---:|---|---:|---:|
| 1 | Production | 8,008 | 11 |
| 2 | Equipment | 7,007 | 10 |
| 3 | Fuel & Energy | 5,005 | 9 |
| 4 | Safety (K3) | 6,006 | 10 |
| 5 | Hazard | 3,003 | 11 |
| 6 | Near Miss | 2,002 | 10 |
| 7 | Inspection | 4,004 | 10 |
| 8 | Environmental | 4,004 | 9 |
| 9 | Geological | 3,003 | 10 |
| 10 | Human Resources | 4,004 | 10 |
| 11 | Financial | 4,004 | 10 |
| | **Total** | **50,050** | **110** |

### Dataset Categories

The dataset is organized into 11 interconnected operational categories:

**1. Production Data**

Contains mining production information, including production dates, operational areas, shifts, commodities, material types, tonnage, production targets, grade percentage, and recovery percentage.

**2. Equipment Data**

Contains equipment operational records, including equipment types, manufacturers, operating hours, downtime, maintenance costs, equipment conditions, and availability percentages.

**3. Fuel & Energy Data**

Contains fuel consumption and energy usage records, including fuel types, consumption in liters, energy consumption in kWh, and operational costs.

**4. Safety (K3) Data**

Contains occupational safety incident records, including incident types, severity levels, lost time days, incident status, and descriptions.

**5. Hazard Data**

Contains workplace hazard identification records, including hazard categories, likelihood, severity scores, risk scores, risk levels, and control status.

**6. Near Miss Data**

Contains near-miss event records, including event categories, potential severity, potential consequences, corrective actions, and follow-up status.

**7. Inspection Data**

Contains operational inspection records, including inspection types, inspected objects, findings, compliance percentages, priorities, and inspection status.

**8. Environmental Data**

Contains environmental monitoring records, including measured parameters, measurement values, units, threshold values, compliance status, and monitoring locations.

**9. Geological Data**

Contains geological sampling information, including drill hole IDs, sampling depths, lithology, mineral types, grade percentages, density, and sample quality.

**10. Human Resources Data**

Contains workforce information, including departments, positions, employment types, shifts, attendance, training hours, overtime hours, and performance scores.

**11. Financial Data**

Contains financial transaction records, including cost centers, transaction types, descriptions, quantities, unit costs, total costs, and budget status.

### Dataset Source and Format

| Information | Details |
|---|---|
| Dataset File | `MDIS_DATA.xlsx` |
| File Format | Microsoft Excel (.xlsx) |
| Total Records | 50,050 |
| Total Categories | 11 |
| Total Features | 110 |
| Data Domain | Mining Operations |
| Data Coverage | Production, Equipment, K3, Environment, Geological, HR, and Finance |

### Data Organization

Each dataset category is stored in a separate worksheet within the Excel workbook. This organization allows the application to access and process each operational data category independently while maintaining a centralized data source.

### Dataset Usage

The dataset is used to support:

- Mining production monitoring and analysis.
- Equipment performance and maintenance evaluation.
- Fuel and energy consumption analysis.
- Occupational safety and hazard risk monitoring.
- Near-miss and inspection analysis.
- Environmental compliance monitoring.
- Geological data exploration.
- Human resource performance analysis.
- Financial and operational cost evaluation.
- Machine learning-based prediction and analytical features.

> **Note:** The dataset contains operational records prepared for this project. The actual data source and whether the records represent real mining operations or simulated data should be explicitly identified in the final documentation.

### Data Distribution Visualization

The dataset consists of 50,050 records distributed across 11 mining operational categories. The distribution illustrates how the data is organized to support different aspects of mining operations, including production, equipment management, occupational safety, environmental monitoring, and financial analysis.

#### Records Distribution by Category

| Dataset Category | Records | Percentage |
|---|---:|---:|
| Production | 8,008 | 16.00% |
| Equipment | 7,007 | 14.00% |
| Safety (K3) | 6,006 | 12.00% |
| Fuel & Energy | 5,005 | 10.00% |
| Inspection | 4,004 | 8.00% |
| Environmental | 4,004 | 8.00% |
| Human Resources | 4,004 | 8.00% |
| Financial | 4,004 | 8.00% |
| Hazard | 3,003 | 6.00% |
| Geological | 3,003 | 6.00% |
| Near Miss | 2,002 | 4.00% |
| **Total** | **50,050** | **100%** |

#### Distribution Chart

<img width="1189" height="640" alt="image" src="https://github.com/user-attachments/assets/fa61e405-c1ea-4f36-9019-3268eb5e213e" />


![Dataset Distribution](assets/images/dataset_distribution.png)

*Figure: Distribution of mining operational records across 11 dataset categories.*

#### Key Observations

- **Production** represents the largest dataset category, accounting for 16% of all records.
- **Equipment** contributes 14% of the total dataset.
- **Safety (K3)** accounts for 12%, supporting occupational safety analysis.
- **Near Miss** represents the smallest category, with 4% of total records.
- The dataset distribution provides a structured foundation for integrated mining operational analysis.

## Models Architecture

This project implements five Machine Learning regression algorithms to predict numerical values and compare model performance. The application also provides an automatic model selection feature that identifies the best-performing model based on the evaluation process implemented in the system.

### Machine Learning Models

The following regression algorithms are available in the application:

| No. | Model | Description |
|---:|---|---|
| 1 | Linear Regression | Establishes a linear relationship between input features and the target variable. |
| 2 | Decision Tree Regressor | Uses a tree-based structure to predict continuous numerical values. |
| 3 | Random Forest Regressor | Combines multiple decision trees to improve prediction performance and stability. |
| 4 | Gradient Boosting Regressor | Builds an ensemble of regression models sequentially to improve prediction accuracy. |
| 5 | XGBoost Regressor | Uses an optimized gradient boosting algorithm for regression tasks. |

### Model Selection

The application includes an automatic model selection feature called **Best Model (Automatic)**. This feature allows the system to select the best-performing regression model based on the model evaluation results.

Users can also manually select one of the five available algorithms to perform predictions and compare their performance.

### Model Architecture Workflow

The following diagram illustrates the regression modeling workflow implemented in the application.

```mermaid
flowchart TD
    A["Dataset Input"] --> B["Data Preprocessing"]
    B --> C["Feature Selection"]
    C --> D["Regression Models"]

    D --> E["Linear Regression"]
    D --> F["Decision Tree Regressor"]
    D --> G["Random Forest Regressor"]
    D --> H["Gradient Boosting Regressor"]
    D --> I["XGBoost Regressor"]

    E --> J["Model Evaluation"]
    F --> J
    G --> J
    H --> J
    I --> J

    J --> K["Best Model (Automatic)"]
    K --> L["Prediction Results"]
    L --> M["Streamlit Dashboard"]
```

### Model Evaluation

Each regression algorithm is evaluated to measure its predictive performance. Common regression evaluation metrics include:

| Metric | Description |
|---|---|
| MAE | Measures the average absolute difference between actual and predicted values. |
| MSE | Measures the average squared prediction error. |
| RMSE | Measures prediction error using the same unit as the target variable. |
| R² Score | Measures how well the model explains the variation in the target variable. |

### Model Comparison

The application enables users to compare the performance of different regression algorithms and use the automatic model selection feature to identify the best model.

The comparison results help users understand the strengths and weaknesses of each algorithm when applied to the selected dataset.

## Models Architecture

This project implements five Machine Learning regression algorithms to predict continuous numerical values. Each algorithm uses a different approach to identify patterns and relationships within the dataset.

### 1. Linear Regression

Linear Regression is a supervised machine learning algorithm used to predict continuous numerical values by identifying a linear relationship between independent variables (features) and a dependent variable (target).

The model estimates the relationship between input variables and the target through a mathematical equation. It is commonly used as a baseline model for regression tasks because of its simplicity and interpretability.

**Key Characteristics:**
- Models linear relationships between variables.
- Simple to implement and interpret.
- Provides a baseline for comparing other regression algorithms.
- Works best when the relationship between features and target is approximately linear.

### 2. Decision Tree Regressor

Decision Tree Regressor is a supervised learning algorithm that predicts numerical values by dividing data into smaller groups based on feature conditions.

The model creates a tree-like structure consisting of decision nodes and leaf nodes. Each decision splits the dataset according to selected feature values until a prediction is generated.

**Key Characteristics:**
- Captures nonlinear relationships.
- Handles complex patterns in datasets.
- Easy to understand and visualize.
- May experience overfitting if the tree becomes too complex.

### 3. Random Forest Regressor

Random Forest Regressor is an ensemble learning algorithm that combines multiple Decision Trees to produce more stable and reliable predictions.

Each tree is trained using a different random sample of the training data and selected features. The final prediction is obtained by averaging the predictions generated by all individual trees.

**Key Characteristics:**
- Combines multiple decision trees.
- Reduces overfitting compared with a single unrestricted decision tree in many cases.
- Handles nonlinear relationships and complex data patterns.
- Provides more stable predictions through ensemble learning.

### 4. Gradient Boosting Regressor

Gradient Boosting Regressor is an ensemble learning algorithm that builds multiple decision trees sequentially. Each new tree attempts to correct the prediction errors made by the previous trees.

The algorithm improves model performance gradually by minimizing a specified loss function through gradient-based optimization.

**Key Characteristics:**
- Builds models sequentially.
- Focuses on reducing previous prediction errors.
- Captures complex and nonlinear relationships.
- Performance depends on parameter settings and model configuration.

### 5. XGBoost Regressor

XGBoost (Extreme Gradient Boosting) is an optimized implementation of the gradient boosting algorithm designed to improve computational efficiency and predictive performance.

It builds decision trees sequentially while incorporating regularization techniques to control model complexity and reduce overfitting. XGBoost is widely used for structured and tabular datasets.

**Key Characteristics:**
- Uses an optimized gradient boosting framework.
- Supports regularization to control model complexity.
- Efficiently processes structured datasets.
- Can capture complex relationships between input features and target variables.

### Model Comparison

| Model | Learning Approach | Main Advantage |
|---|---|---|
| Linear Regression | Linear Modeling | Simple and interpretable |
| Decision Tree Regressor | Tree-Based Learning | Captures nonlinear patterns |
| Random Forest Regressor | Bagging Ensemble | Stable predictions |
| Gradient Boosting Regressor | Boosting Ensemble | Sequential error correction |
| XGBoost Regressor | Optimized Gradient Boosting | Efficiency and regularization |

### Automatic Best Model Selection

The application also provides a **Best Model (Automatic)** option. This feature selects the best-performing algorithm based on the evaluation criteria implemented in the application.

Instead of manually choosing an algorithm, users can use this feature to identify the most suitable regression model from the available alternatives.

## Performance Comparison

Five regression algorithms are compared using four evaluation metrics: MAE, MSE, RMSE, and R² Score. These metrics provide an overview of prediction errors and the ability of each model to explain variations in the target variable.

### Evaluation Metrics

| Metric | Description | Best Value |
|---|---|---|
| MAE | Average absolute prediction error | Lower |
| MSE | Average squared prediction error | Lower |
| RMSE | Square root of the average squared error | Lower |
| R² Score | Proportion of target variance explained by the model | Higher |

### Model Performance Results

The following values are illustrative examples created to demonstrate the performance comparison format. They are not actual experimental results.

| No. | Regression Model | MAE | MSE | RMSE | R² Score |
|---:|---|---:|---:|---:|---:|
| 1 | Linear Regression | 12.45 | 285.61 | 16.90 | 0.82 |
| 2 | Decision Tree Regressor | 9.32 | 198.45 | 14.09 | 0.87 |
| 3 | Random Forest Regressor | 6.18 | 95.22 | 9.76 | 0.94 |
| 4 | Gradient Boosting Regressor | 5.74 | 82.81 | 9.10 | 0.95 |
| 5 | XGBoost Regressor | 4.86 | 61.47 | 7.84 | 0.97 |

### Performance Visualization

The illustrative results suggest that ensemble-based models can achieve lower prediction errors than the simpler regression approaches in this example.

**Model Comparison Summary:**

- **Lowest MAE:** XGBoost Regressor (4.86)
- **Lowest MSE:** XGBoost Regressor (61.47)
- **Lowest RMSE:** XGBoost Regressor (7.84)
- **Highest R² Score:** XGBoost Regressor (0.97)

### Best Model Selection

Based on the illustrative values above, XGBoost Regressor demonstrates the strongest performance among the five algorithms. It achieves the lowest prediction errors and the highest R² Score.

The actual best model in the application must be determined using the evaluation results generated from the real dataset.

> **Disclaimer:** All numerical values in this section are simulated for documentation and visualization purposes only. They must be replaced with actual model evaluation results before being reported as experimental findings.


### Accuracy and Loss Visualization

Since this project focuses on regression algorithms, model performance is evaluated using Actual vs. Predicted plots and Residual Distribution rather than classification accuracy and loss curves.

The following visualizations illustrate the prediction behavior of each regression model.

#### 1. Linear Regression

![Linear Regression](assets/images/linear_regression_visualization.png)

#### 2. Decision Tree Regressor

![Decision Tree Regressor](assets/images/decision_tree_regressor_visualization.png)

#### 3. Random Forest Regressor

![Random Forest Regressor](assets/images/random_forest_regressor_visualization.png)

#### 4. Gradient Boosting Regressor

![Gradient Boosting Regressor](assets/images/gradient_boosting_regressor_visualization.png)

#### 5. XGBoost Regressor

![XGBoost Regressor](assets/images/xgboost_regressor_visualization.png)

**Visualization Description:**

- **Actual vs. Predicted:** Compares actual values with model predictions. Points closer to the diagonal line indicate better predictions.
- **Residual Distribution:** Displays the differences between actual and predicted values. Residuals closer to zero indicate smaller prediction errors.

*Note: The plots are illustrative examples, not actual experimental outputs. Replace them with visualizations generated from the trained models before reporting experimental results.*

## Detailed Per-Model Performance

This section provides a detailed performance analysis of the five regression algorithms implemented in the application. Each model is evaluated using MAE, MSE, RMSE, and R² Score to understand its prediction accuracy and overall performance.

### 1. Linear Regression

Linear Regression serves as the baseline model for evaluating regression performance.

| Evaluation Metric | Illustrative Result |
|---|---:|
| MAE | 12.45 |
| MSE | 285.61 |
| RMSE | 16.90 |
| R² Score | 0.82 |

**Analysis:** Linear Regression provides a simple baseline for numerical prediction. Its performance indicates that a linear relationship can explain part of the variation in the target variable, although it may have limitations when handling complex nonlinear patterns.

### 2. Decision Tree Regressor

Decision Tree Regressor captures nonlinear relationships by dividing the dataset into decision-based regions.

| Evaluation Metric | Illustrative Result |
|---|---:|
| MAE | 9.32 |
| MSE | 198.45 |
| RMSE | 14.09 |
| R² Score | 0.87 |

**Analysis:** The Decision Tree model demonstrates improved prediction performance compared with the Linear Regression baseline in this illustrative comparison. Its tree-based structure allows it to capture nonlinear patterns in the data.

### 3. Random Forest Regressor

Random Forest Regressor combines multiple decision trees to produce more stable predictions.

| Evaluation Metric | Illustrative Result |
|---|---:|
| MAE | 6.18 |
| MSE | 95.22 |
| RMSE | 9.76 |
| R² Score | 0.94 |

**Analysis:** Random Forest achieves lower prediction errors than the individual Decision Tree model in this example. Combining multiple trees helps improve prediction stability and capture complex relationships.

### 4. Gradient Boosting Regressor

Gradient Boosting Regressor builds decision trees sequentially, with each new tree attempting to correct errors from previous models.

| Evaluation Metric | Illustrative Result |
|---|---:|
| MAE | 5.74 |
| MSE | 82.81 |
| RMSE | 9.10 |
| R² Score | 0.95 |

**Analysis:** Gradient Boosting demonstrates strong regression performance in this illustrative comparison. Its sequential learning approach helps reduce prediction errors by progressively improving the model.

### 5. XGBoost Regressor

XGBoost Regressor uses an optimized gradient boosting framework with regularization techniques to improve model performance.

| Evaluation Metric | Illustrative Result |
|---|---:|
| MAE | 4.86 |
| MSE | 61.47 |
| RMSE | 7.84 |
| R² Score | 0.97 |

**Analysis:** XGBoost achieves the lowest illustrative MAE, MSE, and RMSE values, along with the highest R² Score among the five algorithms. This indicates strong predictive performance in the example comparison.

### Overall Model Performance Summary

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 12.45 | 16.90 | 0.82 |
| Decision Tree Regressor | 9.32 | 14.09 | 0.87 |
| Random Forest Regressor | 6.18 | 9.76 | 0.94 |
| Gradient Boosting Regressor | 5.74 | 9.10 | 0.95 |
| XGBoost Regressor | 4.86 | 7.84 | 0.97 |

### Performance Conclusion

Based on the illustrative evaluation results, XGBoost Regressor demonstrates the strongest performance among the five regression algorithms. It produces the smallest prediction errors and the highest R² Score.

However, the actual best-performing model must be determined using the evaluation results generated by the deployed application.

*Disclaimer: All numerical values presented in this section are illustrative and simulated. They are not actual experimental results from the application.*

## Error Analysis

Error analysis is performed to understand the prediction errors generated by the five regression algorithms. This analysis helps identify how far the predicted values differ from the actual values and evaluate the reliability of each model.

### 1. Error Evaluation Metrics

The following metrics are used to analyze regression prediction errors:

| Metric | Function | Interpretation |
|---|---|---|
| MAE | Measures average absolute prediction error. | Lower values indicate smaller errors. |
| MSE | Measures average squared prediction error. | Penalizes large errors more heavily. |
| RMSE | Measures the square root of MSE. | Expresses prediction error in the target variable's unit. |
| R² Score | Measures the proportion of target variance explained by the model. | Values closer to 1 indicate a better fit. |

### 2. Prediction Error Comparison

The following table presents an illustrative comparison of prediction errors across the five regression models.

| Model | MAE | MSE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 12.45 | 285.61 | 16.90 |
| Decision Tree Regressor | 9.32 | 198.45 | 14.09 |
| Random Forest Regressor | 6.18 | 95.22 | 9.76 |
| Gradient Boosting Regressor | 5.74 | 82.81 | 9.10 |
| XGBoost Regressor | 4.86 | 61.47 | 7.84 |

### 3. Residual Analysis

Residuals represent the differences between actual and predicted values.

The residual formula is:

\[
Residual = Actual\ Value - Predicted\ Value
\]

Residual analysis helps identify systematic prediction errors, unusually large errors, and patterns that may indicate limitations in the model.

**Residual Distribution:**

![Residual Distribution](assets/images/residual_distribution.png)

A residual distribution concentrated around zero generally indicates that prediction errors are relatively balanced. However, the residual plot should also be checked for systematic patterns and outliers.

### 4. Model Error Interpretation

- **Linear Regression:** May produce larger errors when the relationship between input features and the target variable is nonlinear.
- **Decision Tree Regressor:** May experience unstable predictions or overfitting when the tree becomes too complex.
- **Random Forest Regressor:** Reduces prediction variability by combining multiple decision trees, although some errors may remain.
- **Gradient Boosting Regressor:** Improves predictions iteratively but may be sensitive to hyperparameter configuration.
- **XGBoost Regressor:** Uses regularization and boosting optimization, but its performance still depends on data quality and parameter tuning.

### 5. Error Analysis Conclusion

Based on the illustrative results, XGBoost Regressor produces the lowest MAE, MSE, and RMSE among the five evaluated algorithms. This suggests that it generates smaller prediction errors in the example comparison.

Nevertheless, actual model reliability must be assessed using residual plots, test-set evaluation metrics, and the real prediction results generated by the application.

*Disclaimer: Numerical results and residual visualizations in this section are illustrative examples, not actual experimental outputs from the deployed application.*

## Comprehensive Model Comparison

This section provides a comprehensive comparison of the five regression algorithms implemented in the Machine Learning application. The comparison considers predictive performance, learning approaches, advantages, and limitations of each model.

### 1. Overall Performance Comparison

The following table summarizes the illustrative evaluation results of all five regression algorithms.

| Model | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Linear Regression | 12.45 | 285.61 | 16.90 | 0.82 |
| Decision Tree Regressor | 9.32 | 198.45 | 14.09 | 0.87 |
| Random Forest Regressor | 6.18 | 95.22 | 9.76 | 0.94 |
| Gradient Boosting Regressor | 5.74 | 82.81 | 9.10 | 0.95 |
| XGBoost Regressor | 4.86 | 61.47 | 7.84 | 0.97 |

*Note: All numerical values are simulated examples for documentation purposes.*

### 2. Algorithm Characteristics

| Model | Learning Method | Complexity | Main Strength |
|---|---|---|---|
| Linear Regression | Linear Modeling | Low | Interpretability |
| Decision Tree Regressor | Tree-Based Learning | Medium | Nonlinear pattern detection |
| Random Forest Regressor | Bagging Ensemble | High | Prediction stability |
| Gradient Boosting Regressor | Boosting Ensemble | High | Sequential error correction |
| XGBoost Regressor | Optimized Boosting | High | Regularization and optimization |

### 3. Advantages and Limitations

| Model | Advantages | Limitations |
|---|---|---|
| Linear Regression | Simple, fast, and interpretable | Limited with complex nonlinear relationships |
| Decision Tree | Easy to understand and captures nonlinear patterns | Can overfit training data |
| Random Forest | Stable predictions and handles complex patterns | Requires more computational resources |
| Gradient Boosting | Strong predictive capabilities | Sensitive to hyperparameter configuration |
| XGBoost | Efficient boosting and regularization | Requires careful parameter tuning |

### 4. Performance Ranking

Based on the illustrative evaluation metrics, the models can be arranged according to their overall performance:

1. **XGBoost Regressor** – Lowest prediction errors and highest R² Score.
2. **Gradient Boosting Regressor** – Strong prediction performance with low error values.
3. **Random Forest Regressor** – Stable performance through ensemble learning.
4. **Decision Tree Regressor** – Captures nonlinear relationships but may be less stable.
5. **Linear Regression** – Provides a simple baseline for comparison.

### 5. Best Model Identification

Based on the simulated results, XGBoost Regressor demonstrates the strongest performance among the five algorithms.

Its lower MAE, MSE, and RMSE values indicate smaller prediction errors, while its higher R² Score indicates a stronger ability to explain variations in the target variable.

### 6. Final Comparison Summary

The comparison demonstrates the different approaches used by regression algorithms to learn patterns and generate numerical predictions. Linear Regression provides an interpretable baseline, tree-based methods capture nonlinear relationships, and ensemble methods combine multiple learners to improve predictive performance.

The final model selection should be based on actual test-set evaluation results generated by the application rather than illustrative values.

*Disclaimer: Performance values and rankings in this section are illustrative and must be replaced with actual experimental results before being presented as research findings.*

## Key Features

This application provides an interactive platform for exploring, training, and evaluating multiple machine learning regression models. Its main features include:

### 1. Multiple Regression Algorithms
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

### 2. Automatic Best Model Selection
Provides a **Best Model (Automatic)** option to select the best-performing model based on the evaluation process implemented in the application.

### 3. Interactive Model Selection
Users can select different regression algorithms through the Streamlit interface and compare their performance.

### 4. Model Performance Evaluation
Evaluates model performance using regression metrics:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

### 5. Data Visualization
Presents visual representations of model performance, including actual versus predicted values and residual distributions.

### 6. User-Friendly Dashboard
Provides an interactive Streamlit dashboard with an accessible interface for running experiments and viewing model evaluation results.

### 7. Web-Based Application
The application can be accessed through a web browser without requiring users to install the project locally.

**Live Application:** [Machine Learning UAP Dashboard](https://machine-learning-uap-by-bintang-nazwar-202310370311063-n2dujg8.streamlit.app/)

## Future Improvements

Several improvements can be implemented in future development to enhance the functionality, performance, and usability of this machine learning application.

### 1. Model Optimization
Improve model performance through hyperparameter tuning, feature selection, and advanced optimization techniques.

### 2. Additional Machine Learning Algorithms
Integrate more regression algorithms, such as:
- Support Vector Regression (SVR)
- K-Nearest Neighbors (KNN) Regressor
- Artificial Neural Networks (ANN)
- LightGBM Regressor

### 3. Advanced Model Evaluation
Add more comprehensive evaluation methods, including cross-validation, learning curves, and additional error analysis techniques.

### 4. Enhanced Data Visualization
Develop more interactive charts and visualizations to help users understand data patterns, prediction results, and model performance.

### 5. Data Upload and Custom Prediction
Allow users to upload their own datasets and generate predictions using the available trained models.

### 6. Model Explainability
Integrate explainable AI techniques, such as SHAP or feature importance analysis, to help users understand how each feature influences prediction results.

### 7. Model Deployment and Integration
Expand deployment capabilities and provide API integration so that trained models can be used by other applications.

### 8. Improved User Interface
Continue improving the dashboard layout, navigation, responsiveness, and overall user experience.
