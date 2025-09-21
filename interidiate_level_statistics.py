# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 23:30:22 2025

@author: vishal
"""

# =============================================================================
# Mean, Median, MAD & Standard Deviation – Real World
# =============================================================================
'''
Problem:
You are analyzing monthly sales data for two shops.

shop1_sales = [2200, 2250, 2300, 2350, 2400, 4000]
shop2_sales = [2000, 2100, 2300, 2500, 2700, 2800]

•	a. Calculate the mean, median, MAD, and standard deviation for both shops.
•	b. Which shop shows higher consistency in sales and why?
•	c. Suppose the outlier in shop1 is corrected to 2450. How do the metrics change?

'''
shop1_sales = [2200, 2250, 2300, 2350, 2400, 4000]
shop2_sales = [2000, 2100, 2300, 2500, 2700, 2800]

from statistics import mean, median, stdev

def mad(x):
    mean_x = mean(x)
    dev=0
    for a in x:
        dev+=abs(a-mean_x)
    return dev/len(x)

# Calculate the mean, median, MAD, and standard deviation for both shops.
# shop1_sales
mean_1 = mean(shop1_sales)
median_1 = median(shop1_sales)
std_dev_1 = stdev(shop1_sales)
mad_1 = mad(shop1_sales)

print("Mean : ",round(mean_1,2), "\nMedian : ",median_1, "\nStandard Deviation : ",round(std_dev_1,2), "\nMAD : ",round(mad_1,2))
# Mean :  2583.33 
# Median :  2325.0 
# Standard Deviation :  697.61 
# MAD :  472.22

mean_2 = mean(shop2_sales)
median_2 = median(shop2_sales)
std_dev_2 = stdev(shop2_sales)
mad_2 = mad(shop2_sales)

print("Mean : ",round(mean_2,2), "\nMedian : ",median_2, "\nStandard Deviation : ",round(std_dev_2,2), "\nMAD : ",round(mad_2,2))
# Mean :  2400 
# Median :  2400.0 
# Standard Deviation :  322.49 
# MAD :  266.67

# b. Which shop shows higher consistency in sales and why?
'''
it looks like shop 2 have higher consistency in sales,
cause it have low standard deviation which represent values
are not spread much.
'''

# c. Suppose the outlier in shop1 is corrected to 2450. How do the metrics change?
new_shop1_sales = [2200, 2250, 2300, 2350, 2400, 2450]
# oulier 4000 changes to 2450 
mean_new_shop1 = mean(new_shop1_sales)
median_new_shop1 = median(new_shop1_sales)
std_dev_new_shop1 = stdev(new_shop1_sales)
mad_new_shop1 = mad(new_shop1_sales)

print("Mean : ",round(mean_new_shop1,2), "\nMedian : ",median_new_shop1, "\nStandard Deviation : ",round(std_dev_new_shop1,2), "\nMAD : ",round(mad_new_shop1,2))
# Mean :  2325 
# Median :  2325.0 
# Standard Deviation :  93.54 
# MAD :  75.0

'''
then, 
mean changes to 2325
and median also 2325 which indicate symmetric data distribution
and standard deciation is 93.54 which is lesser than before 
which make it more consistent sales than shop 2.
'''

# =============================================================================
# 2. Effect of Data Transformation on Spread
# =============================================================================
'''
Problem:

Given the dataset:

data = [25, 30, 35, 40, 45, 50]
•	a. Compute the mean and standard deviation.
•	b. Now apply:
    o	Addition: Add 5 to each value
    o	Multiplication: Multiply each value by 2
    o	Log transformation: Apply np.log(data)
•	c. Discuss the effect of each transformation on center and spread.
'''
data = [25, 30, 35, 40, 45, 50]

# a. Compute the mean and standard deviation.
from statistics import mean, stdev

mean_data = mean(data)
mean_data # 37.5
stdev_data = stdev(data)
stdev_data # 9.354

# b. Now apply:
#     o	Addition: Add 5 to each value
#     o	Multiplication: Multiply each value by 2
#     o	Log transformation: Apply np.log(data)
data1 = [x+5 for x in data]
data1 # [30, 35, 40, 45, 50, 55]

data2 = [x*2 for x in data]
data2 # [50, 60, 70, 80, 90, 100]

import numpy as np
data3 = np.log(data)
data3
# ([3.21887582, 3.40119738, 3.55534806, 3.68887945, 3.80666249,
#        3.91202301])

# c. Discuss the effect of each transformation on center and spread.
center1 = median(data1)
center1 # 42.5
spread1 = stdev(data1)
spread1 # 9.354

center2 = median(data2)
center2 # 75.0
spread2 = stdev(data2)
spread2 # 18.708

center3 = median(data3)
center3 # 3.622
spread3 = stdev(data3)
spread3 # 0.258

'''
as we add 5,then center is changes but spread remains same
as we multiply by 2, center and spread both are changes
but as we take logs of the data, center is reduces and spread is literally
lowest to 0.258 (minimum).
'''

# =============================================================================
# 3. Density Curve vs Histogram
# =============================================================================
'''
Problem:
Generate 1000 height values assuming a normal distribution (mean=160 cm, std=10 cm).
•	a. Plot histogram and KDE using seaborn.
•	b. Manually create bins (intervals of 5 cm) and compute relative frequency.
•	c. Approximate the area under the density curve between 150–170 cm. 
        What does it represent?
'''
import numpy as np
values = np.random.normal(160, 10, 1000)

# a. Plot histogram and KDE using seaborn.
import seaborn as sns
sns.displot(values, kde=True)

# b. Manually create bins (intervals of 5 cm) and compute relative frequency.
sns.histplot(values, binwidth=5)
from collections import Counter
counter = Counter(values)
total = len(values)
relative = {num : round(count/total) for num, count in counter.items()}

print(relative)

# c. Approximate the area under the density curve between 150–170 cm. 
#         What does it represent?
sns.displot(values, kde=True)

z_1 = (150-160)/10
z_2 = (170-160)/10

from scipy.stats import norm

area = norm.cdf(z_2) - norm.cdf(z_1)
print(f"Area: {area:.4f}")
# Area: 0.6827

# =============================================================================
# 4. Skewness & Kurtosis Comparison
# =============================================================================
'''
Problem:
Generate three datasets:
•	A left-skewed dataset
•	A right-skewed dataset
•	A symmetric dataset (normal)
For each:
•	a. Plot histogram and calculate skewness and kurtosis using scipy.stats
•	b. Interpret the shape and tail behavior
'''
import numpy as np

left_data = np.random.beta(a=5, b=1, size=100)
right_data = np.random.beta(a=1, b=5, size=100)
symm_data = np.random.beta(a=5, b=5, size=100)

# a. Plot histogram and calculate skewness and kurtosis using scipy.stats
import seaborn as sns
sns.histplot(left_data)
sns.histplot(right_data)
sns.histplot(symm_data)

from scipy.stats import kurtosis, skew
skew_kurt = [[skew(x), kurtosis(x)] for x in [left_data, right_data, symm_data]]

for s, k in skew_kurt:
    print(round(s,4), round(k,4))

#              Skewness    Kurtosis
# left_data    -0.6623      0.2264
# right_data    1.2918      2.1284
# symm_data    -0.002      -0.412

# b. Interpret the shape and tail behavior
import seaborn as sns
sns.distplot(left_data)
'''
as the data is left skewed so it have a long tail at left side
and does not have a bell-curve shape, and mean << median
'''

sns.distplot(right_data)
'''
the is right skewed cause it have a long tail at right side 
of the graph and the mean >> median
'''

sns.distplot(symm_data)
'''
data is normal, as it shows a bell-curve shape and mean =~ median =~ mode
and does not show any tail at any side of the graph
'''

# =============================================================================
# 5. Chebyshev's Inequality on Unknown Distribution
# =============================================================================
'''
Problem:
A dataset has mean income = ₹50,000 and standard deviation = ₹12,000.
•	a. Without knowing the distribution, use Chebyshev’s theorem to estimate 
        what percentage of individuals earn between ₹26,000 and ₹74,000.
•	b. Compare this with the Empirical Rule (assuming normal distribution).

'''
# =============================================================================
# 6. Real-World Log Transformation
# =============================================================================
'''
Problem:
Load a CSV file (or generate synthetic) containing:
•	Population sizes of 1000 cities
•	Income distribution of households
Tasks:
•	a. Plot histograms for both features
•	b. Apply log transformation and re-plot
•	c. Explain how log helps in compressing skewed data
•	d. Comment on interpretability after transformation
'''

# =============================================================================
# 7. SciPy Applications – Linear Algebra and Interpolation
# =============================================================================
'''
Problem:
•	a. Create a 3x3 matrix and compute its determinant using scipy.linalg.det()
•	b. Use scipy.interpolate.interp1d() to interpolate the following points and estimate y at x = 3.5:
x = [1, 2, 4, 5]
y = [1, 4, 2, 5]
'''