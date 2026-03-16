# Course: Data Science for Decision Making  
## Module: Extension of [LINK](https://github.com/gnlmano/Probability-of-Death-KNN)

### Neural Network Extension

This extension explores how a **neural network approach** compares to the traditional tabular models used in the original project. The focus was not necessarily to outperform tree-based methods, but to understand how deep learning workflows apply to structured medical data.

A feed-forward neural network was implemented in **PyTorch**, using a standard tabular architecture with two fully connected layers and dropout regularization. One key challenge in the dataset is the **high-cardinality ICD-9 diagnosis feature**, which contains hundreds of possible codes. Instead of one-hot encoding this variable, an **embedding layer** was used to learn a dense representation of diagnosis codes during training.

To avoid data leakage, preprocessing (imputation, scaling, and encoding) was fit only on the training data and then applied to validation and test sets. The ICD-9 vocabulary was also built exclusively from the training split, with unseen codes mapped to an unknown category. The neural network was trained using mini-batch gradient descent with **Adam optimization**, **cross-entropy loss**, and **early stopping based on validation ROC-AUC**.

A small **grid search** was performed over key hyperparameters (learning rate, embedding dimension, hidden layer sizes, dropout, and weight decay). This allowed exploration of how architectural and optimization choices affect performance in tabular neural networks.

The final neural network achieved lower predictive performance than the previously tested **XGBoost model**, which is consistent with typical results on small-to-medium tabular datasets. Tree-based methods often have a structural advantage in this setting, whereas neural networks tend to excel with very large datasets or unstructured data.

Despite this, the exercise provided valuable experience in:

- implementing neural networks in **PyTorch**
- using **embeddings for high-cardinality categorical features**
- building reusable **training and evaluation pipelines**
- performing **hyperparameter tuning and early stopping**

Overall, this extension demonstrates how deep learning can be applied to tabular clinical data and highlights the practical trade-offs between neural networks and tree-based methods.