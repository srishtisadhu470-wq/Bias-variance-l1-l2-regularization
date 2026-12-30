# Bias-variance-l1-l2-regularization

## About the Project

This project explores the behaviour of Logistic Regression through controlled experiments on synthetic datasets. It focuses on understanding how irrelevant and correlated features, regularization, and training set size affect model performance and generalization.

Using L1 and L2 regularization, the experiments examine coefficient shrinkage, sparsity, overfitting and underfitting. The project also includes deliberate failure testing to understand how changes in experimental conditions can affect model behaviour.

## Experiments

The project covers five experiments:

1. **Irrelevant Features:** Studied how adding noise features affects overfitting and generalization.
2. **Regularization:** Compared L1 and L2 regularization across different values of `C`.
3. **Correlated Features:** Examined how correlated features influence learned coefficients under L1 and L2.
4. **Learning Curves:** Analysed the effect of increasing training set size on model performance.
5. **Failure Testing:** Investigated the effects of strong regularization, feature scaling, and target leakage.

## Visualizations

The `graphs` folder contains the individual plots generated during the experiments. These graphs help illustrate changes in model performance, coefficient behaviour, and generalization across different experimental settings.

## Tools & Libraries

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Project Structure

project/
│
├── Dataset_Generator.py
├── exp_1.ipynb
├── Dexp2_reg_sweep.ipynb
├── exp_3.ipynb
├── exp_4.ipynb
├── exp_5_break_it.ipynb
│
└── graphs/

## Key Takeaway

The project highlights how dataset conditions and modelling choices influence Logistic Regression, demonstrating why evaluating generalization is just as important as measuring model performance.
