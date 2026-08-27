import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# NumPy
a = np.array([1,2,3,2,3,4,3,4,5,6])
b = np.array([7,2,10,2,7,4,9,4,9,8])
print("Common:", np.intersect1d(a,b))

a = np.array([2,6,1,9,10,3,27])
print("Between 5-10:", a[(a>=5)&(a<=10)])

print("2D Array:\n", np.arange(8).reshape(2,4))

# Pandas
df = pd.DataFrame(np.arange(15).reshape(5,3))
print("\nDataFrame:\n", df)
print("Shape:", df.shape)
print("First rows:\n", df.head())
print("Column type:", type(df[0]))

ser = pd.Series([10,20,30,40,50])
print("Statistics:", ser.describe())

# Matplotlib
x = np.arange(0,6.1,0.3)
plt.plot(x,x,"ro",x,x**2,"bs",x,x**3,"g",x,x**4,":")
plt.xlim(0,6)
plt.ylim(0,125)
plt.show()

height = [179,155,191,152,188,177]
names = ['QA','WB','EC','RD','TE','YF']
plt.bar(names,height)
plt.title("Height Comparison")
plt.show()

x = np.random.randn(100000)
plt.hist(x,bins=10)
plt.title("Histogram")
plt.show()

# TensorFlow + Machine Learning
print("\nTensorFlow: open-source framework, deep learning, CPU/GPU, distributed computing.")
print("Limitations: learning curve, complex debugging, resource intensive.")
print("Supervised ML: labelled data - Classification/Regression.")
print("Unsupervised ML: unlabelled data - Clustering/Dimensionality Reduction.")