# Applying Transformations to Diverse Feature Sets in Machine Learning

This video explains how to effectively apply different transformations to heterogeneous feature sets using **scikit-learn** utilities, specifically focusing on **ColumnTransformer** and **TransformedTargetRegressor**. These tools enable seamless preprocessing of numerical and categorical features, as well as transformation of target variables, essential for robust machine learning pipelines.

## 1. Transforming Diverse Feature Sets with ColumnTransformer

When training data includes mixed feature types such as numerical and categorical features, applying suitable transformations separately is essential. The **ColumnTransformer** class from `sklearn.compose` allows applying different preprocessing steps to designated subsets of features and then combining their outputs into a single transformed dataset.

- **Purpose:** 
  - Handle heterogeneous data by applying different transformers to specified feature columns.
  - Concatenate the individual transformed outputs into a unified feature matrix.
- **Key characteristics:**
  - Works on arrays or pandas DataFrames.
  - Supports combining feature selection and transformation pipelines into one composite transformer.

### Example Usage and Workflow

- Instantiate the `ColumnTransformer` by specifying tuples:
  - Each tuple includes a **name** (arbitrary identifier),
  - The **transformer** object (e.g., scalers, encoders),
  - The **column indices or names** corresponding to the features on which the transformer should be applied.

- Example scenario:
  - Dataset with 6 samples and 2 features:
    - Feature 1: Numeric (e.g., weight)
    - Feature 2: Categorical (e.g., gender)
  - Applied Transformers:
    - `MaxAbsScaler` on the numeric column (scales values by the maximum absolute value).
    - `OneHotEncoder` on the categorical column (converts categories to binary vectors).
  
- Transformation results:
  - The numeric feature values are scaled such that the maximum absolute value becomes 1.
  - The categorical feature is expanded into two columns representing the one-hot encoded categories (e.g., "male" and "female").
  - The final transformed feature matrix concatenates these results, preserving the feature structure for downstream models.

## 2. Transforming the Target Variable with TransformedTargetRegressor

Machine learning models often require transforming the **target variable (label)**—for example, to stabilize variance or meet model assumptions. The **TransformedTargetRegressor** class facilitates such transformations directly during model fitting and prediction, while ensuring outputs are mapped back to the original scale.

- **Key functionality:**
  - Applies a specified transformation (e.g., log, square root) on the target variable before model fitting.
  - Uses an inverse transformation to convert predicted values back to the original target scale.
  - Supports any base regressor (e.g., linear regression).

### Example Usage and Workflow

- Create a `TransformedTargetRegressor` object by specifying:
  - **regressor**: A base regressor model, such as linear regression.
  - **func**: A function applied to transform the target (e.g., `np.log`).
  - **inverse_func**: The inverse function to map predictions back (e.g., `np.exp` for log).
  
- When the `.fit()` method is called:
  - The regressor fits using the transformed target values.
- When `.predict()` is called:
  - Predictions are made in the transformed space.
  - Predictions are inverse-transformed before output, thus matching the original target scale.

- This process maintains model interpretability and accuracy for targets with non-linear patterns.

| Class                  | Purpose                                    | Input Types                | Output                         |
|------------------------|--------------------------------------------|----------------------------|--------------------------------|
| **ColumnTransformer**  | Apply different transformations to feature subsets | Columns of feature matrix (numerical, categorical) | Single concatenated transformed feature matrix |
| **TransformedTargetRegressor** | Transform target variable for regression | Original target values (labels) | Predicted values transformed back to original scale |

## 3. Key Insights and Practical Takeaways

- **Handling heterogeneous features**: `ColumnTransformer` enables customized, column-wise transformations within one estimator pipeline, which simplifies preprocessing diverse feature types without manual concatenation.
- **Target variable transformation**: Modeling challenging targets (e.g., skewed distributions) can be improved by transforming them during training; `TransformedTargetRegressor` automates this while preserving output interpretability.
- **Inverse transformations** are crucial for target transformations to ensure predictions are meaningful in the original measurement scale.
- Use meaningful **names** for transformers inside `ColumnTransformer` to refer to components easily and maintain code clarity.
- These scikit-learn utilities promote **modular and reproducible machine learning workflows** by integrating feature and target preprocessing steps seamlessly.

## Summary

This video covers core scikit-learn tools for preprocessing complex datasets:

- The **ColumnTransformer** manages different feature-type-specific transformations in a single pipeline stage — such as scaling numeric features and encoding categorical variables.
- The **TransformedTargetRegressor** applies transformations to regression targets, fitting models on transformed labels and providing inverse-transformed predictions.
  
Together, these tools provide robust, flexible preprocessing capabilities critical for building reliable and interpretable machine learning models.
