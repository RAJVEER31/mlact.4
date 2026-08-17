from sklearn.datasets import make_classification
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import numpy as np
x, y = make_classification(
    n_samples=100,
    n_features=1,
    n_classes=2,
    n_clusters_per_class=1,
    flip_y=0.03,
    n_informative=1,
    n_redundant=0,
    n_repeated=0
)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, random_state=1
)
log_reg = LogisticRegression()
log_reg.fit(x_train, y_train)
print("Coefficient:", log_reg.coef_)
print("Intercept:", log_reg.intercept_)
y_pred = log_reg.predict(x_test)
print("Predictions:", y_pred)
x_curve = np.linspace(x.min(), x.max(), 300).reshape(-1, 1)
y_curve = log_reg.predict_proba(x_curve)[:, 1]
plt.scatter(x, y, c=y, cmap='rainbow', label='Data')
plt.plot(
    x_curve,
    y_curve,
    color='black',
    linewidth=2,
    label='Logistic Curve'
)
plt.axhline(
    0.5,
    color='gray',
    linestyle='--',
    label='Decision Boundary'
)
plt.xlabel('X')
plt.ylabel('Probability of Class 1')
plt.title('Logistic Regression with Logistic Curve')
plt.legend()
plt.show()