from sklearn.datasets import load_breast_cancer

# load dataset
data = load_breast_cancer()

# construct
feature_matrix_X = data.data
target_vector_y = data.target

# report shape
print(f"Shape of X: {feature_matrix_X.shape}") # (569, 30)
print(f"Shape of y: {target_vector_y.shape}") # (569,)

# report number of samples belonging to each class
count0 = 0
count1 = 0

for row in target_vector_y:
    if row == 0:
        count0 += 1
    else:
        count1 += 1

print(f"Number of samples in class 0: {count0}") # 212
print(f"Number of samples in class 1: {count1}") # 357

# Brief discussion:
# - The dataset is slightly imbalanced as there are more class 0 than class 1
# - Class balance matters in classification because if one class appears to be larger than the other, the model may become biased toward
# the majority of that class more often. Balancing is important so that the model has enough information for higher quality predictions.