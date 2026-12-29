import numpy as np
import seaborn as sns 
import matplotlib.pyplot as plt 
import pandas as pd 
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import adfuller
#downloading and cleaning the dataset
df = pd.read_csv("data/stock_data.csv")
print(df.head())
print("missing values:", df.isnull().sum())
df.drop(columns= "Unnamed: 0", inplace= True)
print(df.head())

#plotting high stock prices, since its a continues datatype ill use a line graph
sns.set(style= "whitegrid")
plt.figure(figsize=(12,6))
sns.lineplot(data=df, x = df.index, y = "High", label= "High Price", color="Blue")
plt.xlabel("Date")
plt.ylabel("High")
plt.title("Peak price over time")
plt.savefig("peak_price.png")
plt.show()
#resampling the data too better understand the trend 
df["Date"] = pd.to_datetime(df["Date"], format= "%m/%d/%Y")
df = df.set_index("Date")
resampled_df = df.resample('ME').mean(numeric_only= True)
sns.set(style= "whitegrid")
plt.figure(figsize=(12,6))
sns.lineplot(data= resampled_df, x= resampled_df.index, y= "High", label = "average peak price per month", color = "Blue")
plt.xlabel("monthly date")
plt.ylabel("peak")
plt.title("resampling of monthly peak price")
plt.show() 

#detecting seasonality using ACF(autocorrelation). 
if "Date" not in df.columns:
    print("Date is already the index or not in DF")
else:
    df.set_index("Date", inplace= True)
plt.figure(figsize=(12,6))
plot_acf(df["High"], lags= 40)
plt.xlabel("lag")
plt.ylabel("Autocorrelation")
plt.title("ACF graph")
plt.show()
#the data peaks at regular intervals which suggests seasonality is present

#performing the ADF test for stationarity 
result = adfuller(df["High"])
print("ADF stat", result[0])
print("P-value", result[1])
print("Vital Values", result[4])
#p-value qauntifies how compatible our data is with the Null Hypothesis

#Differencing to get stationarity, which involves subtracting previous observations from current observation to remove trends / seasonality
df["High_Diff"] = df["High"].diff()
plt.figure(figsize=(12,6))
plt.plot(df["High"], label= "Original", color = "blue")
plt.plot(df["High_Diff"], label="Differenced Peak", linestyle = "--", color = "green" )
plt.legend()
plt.savefig("differential_graph.png")
plt.title("original vs differenced")
plt.show()

#smoothing data with a moving average. used to transform a time series into a new series. which represents changes between consecutive observations
windowsize = 120
df["High_smoothed"] = df["High"].rolling(window= windowsize).mean()

plt.figure(figsize=(12,6))
plt.plot(df["High"], label= "Original High", color= "blue")
plt.plot(df["High_smoothed"], label= f"Moving average(window = {windowsize})", linestyle= "--", color="red")
plt.xlabel("Date")
plt.ylabel("High")
plt.title("Original vs Moving")
plt.legend()
plt.show()
#this gets the average of the high column with a window size of 120(per qaurter) too smooth out the line
#combined data set original vs differenced
df_combined= pd.concat([df["High"], df["High_Diff"]], axis=1)
print(df_combined.head())
#NaN value so we will drop that
df.dropna(subset= ["High_Diff"], inplace= True)
print(df["High_Diff"].head())

#we will now conduct the ADF test to look for stationarity
result1 = adfuller(df["High_Diff"])
print("ADF_stat:", result1[0])
print("P-value:", result1[1])
print("Vital values:", result1[4])
