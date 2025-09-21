# -*- coding: utf-8 -*-
"""
Created on Sat Aug 16 00:24:30 2025

@author: vishal
"""

# =============================================================================
# Section 1: Central Tendency and Spread
# =============================================================================
'''
Q1. [Theory + Python] 
Given the dataset data = [70, 72, 75, 68, 69, 74, 71, 76], 
write Python code to compute:
a. Mean
b. Median
c. Mean Absolute Deviation (MAD)
d. Standard Deviation
'''
data = [70, 72, 75, 68, 69, 74, 71, 76]

# Mean
mean_data = sum(data)/len(data)
mean_data # 71.875

# Median
import numpy as np
median_data = np.median(data)
median_data # 71.5

# Mean Absolute Error
from sklearn.metrics import mean_absolute_error
mean_list = [mean_data for _ in range(len(data))]
mean_absolute_error_data = mean_absolute_error(data, mean_list)
mean_absolute_error_data # 2.375

# Standard Deviation
standard_deviation_data = np.std(data)
standard_deviation_data # 2.712

'''
Q2. [Interpretation] 
Two students scored the same average marks in two different subjects, but the 
spread of scores is different.
a. What statistical measure can help compare the variability of their scores?
b. Why is MAD insufficient in certain distributions?
'''
# a. we can use standard deviation or mean deviation to find the spread of the 
# data scored by the students and skewness.

# b.Because it mesure spread about the mean and ignore the shape of distribution
# and the skewness.

# =============================================================================
# Section 2: Data Transformation and Effects
# =============================================================================
'''
Q3. [Application] 
A dataset has a mean of 60 and standard deviation of 10. Each data point is 
increased by 5.
a. What will be the new mean and standard deviation?
b. Now, multiply each point by 2. What happens to the mean and standard deviation?
'''
# a : new mean will be 60+5 = 65 and standard deviation never changes it will 
# remain same.
# b : new mean will be 60*2 = 120 and srandard deviation is 10*2 = 20.

'''
Q4. [Code] 
Simulate the above transformations using Python and numpy for 
data = np.array([60, 65, 55, 70, 50]).
'''
import numpy as np
data = np.array([60, 65, 55, 70, 50])
mean = np.mean(data)
mean # 60
std_deviation = np.std(data)
std_deviation # 7.07

# a :
new_data = data+5
new_data
# array([65, 70, 60, 75, 55])

new_mean = np.mean(new_data)
new_mean # 65
new_std_deviation = np.std(new_data)
new_std_deviation # 7.07 (Unchanged)

# b :
new_data1 = data*2
new_data1
# array([120, 130, 110, 140, 100])

mean_data1 = np.mean(new_data1)
mean_data1 # 120
std_deviation_data1 = np.std(new_data1)
std_deviation_data1 # 14.1 (Multiplied by 2)

# =============================================================================
# Section 3: Histogram & Density Curves
# =============================================================================
'''
Q5. [Visualisation] 
Using matplotlib and seaborn, plot a histogram and its corresponding density 
curve for randomly generated marks of 100 students.
Explain what the peak and spread of the curve indicate.
'''
import seaborn as sns
import matplotlib.pyplot as plt
from numpy import random

np.random.seed(42)
marks = np.random.normal(loc=60, scale=10, size=100)

sns.histplot(data=marks, kde=True, bins=10)
plt.xlabel("Marks")
plt.ylabel("Counts")
plt.title("Marks of Students")
plt.show()

# Peak of the curve:
# The highest point (mode region) shows where most student's marks are concentrated. 
# If the peak is around 60, it means many students scored near the mean.

# Spread of the curve:
# The width of the curve reflects variability in marks. 
# A wider spread means student's marks are more dispersed (greater standard deviation), 
# while a narrower spread means scores are closer to each other.

# =============================================================================
# Section 4: Normal Distribution & Skewness
# =============================================================================
'''
Q6. [Theory] 
Define and give examples of:
a. Symmetrical Distribution
b. Left-skewed Distribution
c. Right-skewed Distribution
d. Kurtosis
'''
# a : symmetrical Distribution means Mean=Mode=Median
# b : Mean < Mode < Median
# c : Mean > Mode > Median
# d : kurtosis measures the tailedness of the distribution

'''
Q7. [Code] 
Generate left-skewed and right-skewed distributions using Python. 
Plot them using histograms.
'''
# Left-Skewed
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

left_data = np.random.beta(a=5, b=1, size=100)
sns.distplot(left_data)
plt.hist(left_data)

right_data = np.random.beta(a=1, b=5, size=100)
sns.distplot(right_data)
plt.hist(right_data)

# =============================================================================
# Section 5: Chebyshev’s Inequality
# =============================================================================
'''
Q8. [Problem Solving] 
Given a dataset with:
- Mean salary (μ) = ₹40,000
- Standard Deviation (σ) = ₹10,000

Use Chebyshev’s Theorem to find:
a. The minimum % of employees earning between ₹20,000 and ₹60,000.
b. Compare it to the normal distribution assumption (empirical rule).
'''

# a :
# Chebyshev’s Theorem
# Interval ₹20,000 to ₹60,000 is ±₹20,000 from the mean = 2σ.
# Minimum proportion within 2σ 
# 0.75 → at least 75% of employees.

# b :
# Under normal distribution (empirical rule)
# Within 2σ ≈ about 95% (more precisely ~95.45%).

# =============================================================================
# Section 6: Log Transformation in ML
# =============================================================================
'''
Q9. [Python Application] 
You are given a highly skewed income dataset. 
Apply np.log() transformation and plot the result.
Discuss how the transformation helps in ML models.
'''
import numpy as np
import seaborn as sns

income = np.random.beta(a=5, b=2, size=1000)
income # in Lakhs

sns.distplot(income)

log_income = np.log1p(income)
sns.distplot(log_income)

# Log Transformation help to take out skewness
# of the data which helps in the model training

# =============================================================================
# Section 7: SciPy Applications
# =============================================================================
'''
Q10. [SciPy Hands-on] 
Write Python code using SciPy to:
a. Compute integral of f(x) = x^2 from 0 to 1
b. Interpolate given data points
c. Perform basic image transformation using scipy.ndimage
'''
import scipy.integrate as integrate

f = lambda x: x**2

result, error = integrate.quad(f, 0, 1)
result

from scipy import ndimage

ndimage.histogram(result, min=result, max=10, bins=10)
