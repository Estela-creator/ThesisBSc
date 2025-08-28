# -*- coding: utf-8 -*-
"""
Created on Tue May 21 17:41:39 2024

@author: ekaza
"""

import pandas as pd
import os

lst_failed = []
lst_successful = []

dir_lst_failed = os.listdir("C://Users//ekaza//Documents//BSc Thesis//import_AR//failed_trials")
dir_lst_successful = os.listdir("C://Users//ekaza//Documents//BSc Thesis//import_AR//successful_trials")

for file in dir_lst_failed:
    df = pd.read_csv("C://Users//ekaza//Documents//BSc Thesis//import_AR//failed_trials//" + file, sep = ";", header = None)
    lst_failed.append(df)


for file in dir_lst_successful:
    df = pd.read_csv("C://Users//ekaza//Documents//BSc Thesis//import_AR//successful_trials//" + file, sep = ";", header = None)
    lst_successful.append(df)
    
##number rows should be the same 
set_common_elements = set(lst_failed[0][0])
for file in lst_failed + lst_successful:
    set_common_elements = set_common_elements & set(file[0])

print(set_common_elements)

dim_lst_failed = []
for file in lst_failed:
    number = 0
    for place in file[0]:
        if place not in set_common_elements:
            file = file.drop([number])
        
        number += 1
    dim_lst_failed.append(file)    

dim_lst_successful = []
for file in lst_successful:
    number = 0
    for place in file[0]:
        if place not in set_common_elements:
            file = file.drop([number])
        
        number += 1
    dim_lst_successful.append(file)
    
eeg_lst_failed = []
    
for file in dim_lst_failed:
   
    lst_file = []
    number_of_trials = (len(file.columns) -1)/32
    file = file.iloc[:, 1:]
    file = file.reset_index(drop = True)
   
    teller = 0
    while teller < number_of_trials:
        teller1 = 0   
        lst_new = []
        while teller1 < 32:
            for element in list(file.iloc[:, teller1 + teller * 32]):
                lst_new.append(element)
            teller1 += 1
       
        teller += 1
        lst_file.append(lst_new)
      
 
    eeg_lst_failed.append(lst_file)
    
    

eeg_lst_successful = []
    
for file in dim_lst_successful:

    lst_file = []
    number_of_trials = (len(file.columns) -1)/32
    file = file.iloc[:, 1:]
    file = file.reset_index(drop = True)

    teller = 0
    while teller < number_of_trials:

        teller1 = 0   
        lst_new = []
        while teller1 < 32:
     
            for element in list(file.iloc[:, teller1 + teller * 32]):
                
                lst_new.append(element)
            teller1 += 1
       
        teller += 1
        lst_file.append(lst_new)
      
 
    eeg_lst_successful.append(lst_file)
    
final_eeg_failed = []
for file in eeg_lst_failed:
 
    for lst in file:
 
    
        final_eeg_failed.append(lst)
            
final_eeg_successful = []
for file in eeg_lst_successful:
    for lst in file:
        final_eeg_successful.append(lst)   
        
full_data = pd.concat([pd.DataFrame(final_eeg_failed), pd.DataFrame(final_eeg_successful)])

df_target = pd.DataFrame(["0"] * 2747 + ["1"] * 2800)
#########THETA BAND############################################################

    
    
from sklearn.neural_network import MLPClassifier

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

df_theta = full_data.iloc[:, 99:264]

X = df_theta
y = df_target


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# Standardize features by removing the mean and scaling to unit variance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Create an MLPClassifier model
mlp = MLPClassifier(hidden_layer_sizes=(64, 32),
                    max_iter=1000, random_state=42)


# Train the model on the training data
mlp.fit(X_train, y_train)
 
# Make predictions on the test data
y_pred = mlp.predict(X_test)
 
# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Theta band: {accuracy:.2f}")


# Generate a classification report
class_report = classification_report(y_test, y_pred)
print("Classification Report:\n", class_report)



############DELTA BAND#########################################


df_delta = full_data.iloc[:, :99]

X = df_delta
y = df_target


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# Standardize features by removing the mean and scaling to unit variance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Create an MLPClassifier model
mlp = MLPClassifier(hidden_layer_sizes=(64, 32),
                    max_iter=1000, random_state=42)


# Train the model on the training data
mlp.fit(X_train, y_train)
 
# Make predictions on the test data
y_pred = mlp.predict(X_test)
 
# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Delta band: {accuracy:.2f}")


# Generate a classification report
class_report = classification_report(y_test, y_pred)
print("Classification Report:\n", class_report)
########DELTA & THETA###########################################################


df_delta_theta = full_data.iloc[:, :264]

X = df_delta_theta
y = df_target


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# Standardize features by removing the mean and scaling to unit variance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Create an MLPClassifier model
mlp = MLPClassifier(hidden_layer_sizes=(64, 32),
                    max_iter=1000, random_state=42)


# Train the model on the training data
mlp.fit(X_train, y_train)
 
# Make predictions on the test data
y_pred = mlp.predict(X_test)
 
# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Delta and Theta Band: {accuracy:.2f}")


# Generate a classification report
class_report = classification_report(y_test, y_pred)
print("Classification Report:\n", class_report)




########ALL DATA###################################################################

X = full_data
y = df_target


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# Standardize features by removing the mean and scaling to unit variance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Create an MLPClassifier model
mlp = MLPClassifier(hidden_layer_sizes=(64, 32),
                    max_iter=1000, random_state=42)


# Train the model on the training data
mlp.fit(X_train, y_train)
 
# Make predictions on the test data
y_pred = mlp.predict(X_test)
 
# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy all frequenties: {accuracy:.2f}")


# Generate a classification report
class_report = classification_report(y_test, y_pred)
print("Classification Report:\n", class_report)


###########THETA PLEK SPECIFIEK#######################################


 

##############DATA FCZ####################################################

    
eeg_lst_failed = []
    
for file in dim_lst_failed:
   
    lst_file = []
    number_of_trials = (len(file.columns) -1)/32
    file = file.iloc[18, 1:]
    file = file.reset_index(drop = True)
   
    teller = 0
    while teller < number_of_trials:
      
   
       
         
        lst_file.append(list(file.iloc[teller * 32: (teller + 1) * 32]))
        
           
       
        teller += 1
       
      
 
    eeg_lst_failed.append(lst_file)
    
    

eeg_lst_successful = []
    
for file in dim_lst_successful:

    lst_file = []
    number_of_trials = (len(file.columns) -1)/32
    file = file.iloc[18, 1:]
    file = file.reset_index(drop = True)

    teller = 0
    while teller < number_of_trials:
 

           
        lst_file.append(list(file.iloc[teller * 32: (teller + 1) * 32]))
        
       
        teller += 1
       
      
 
    eeg_lst_successful.append(lst_file)
    
final_eeg_failed = []
for file in eeg_lst_failed:
 
    for lst in file:
 
    
        final_eeg_failed.append(lst)
            
final_eeg_successful = []
for file in eeg_lst_successful:
    for lst in file:
        final_eeg_successful.append(lst)   

full_data_FCz = pd.concat([pd.DataFrame(final_eeg_failed), pd.DataFrame(final_eeg_successful)])
  
df_theta_FCz = full_data_FCz.iloc[:, 4:9]



X = df_theta_FCz
y = df_target


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# Standardize features by removing the mean and scaling to unit variance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Create an MLPClassifier model
mlp = MLPClassifier(hidden_layer_sizes=(8, 4),
                    max_iter=1000, random_state=42)


# Train the model on the training data
mlp.fit(X_train, y_train)
 
# Make predictions on the test data
y_pred = mlp.predict(X_test)
 
# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Theta FCz: {accuracy:.2f}")


# Generate a classification report
class_report = classification_report(y_test, y_pred)
print("Classification Report:\n", class_report)


##########FRONTO PARIENTIAL THETA DATA#######################################

set_common_elements = {"Fz", "FC3", "FC1", "F6", "FC4", "FC6", "FCz", "FT8", "F2", "FC2"}


dim_lst_failed = []
for file in lst_failed:
    number = 0
    for place in file[0]:
        if place not in set_common_elements:
            file = file.drop([number])
        
        number += 1
    dim_lst_failed.append(file)    

dim_lst_successful = []
for file in lst_successful:
    number = 0
    for place in file[0]:
        if place not in set_common_elements:
            file = file.drop([number])
        
        number += 1
    dim_lst_successful.append(file)
    
eeg_lst_failed = []
    
for file in dim_lst_failed:
   
    lst_file = []
    number_of_trials = (len(file.columns) -1)/32
    file = file.iloc[:, 1:]
    file = file.reset_index(drop = True)
   
    teller = 0
    while teller < number_of_trials:
        teller1 = 0   
        lst_new = []
        while teller1 < 32:
            for element in list(file.iloc[:, teller1 + teller * 32]):
                lst_new.append(element)
            teller1 += 1
       
        teller += 1
        lst_file.append(lst_new)
      
 
    eeg_lst_failed.append(lst_file)
    
    

eeg_lst_successful = []
    
for file in dim_lst_successful:

    lst_file = []
    number_of_trials = (len(file.columns) -1)/32
    file = file.iloc[:, 1:]
    file = file.reset_index(drop = True)

    teller = 0
    while teller < number_of_trials:

        teller1 = 0   
        lst_new = []
        while teller1 < 32:
     
            for element in list(file.iloc[:, teller1 + teller * 32]):
                
                lst_new.append(element)
            teller1 += 1
       
        teller += 1
        lst_file.append(lst_new)
      
 
    eeg_lst_successful.append(lst_file)
    
final_eeg_failed = []
for file in eeg_lst_failed:
 
    for lst in file:
 
    
        final_eeg_failed.append(lst)
            
final_eeg_successful = []
for file in eeg_lst_successful:
    for lst in file:
        final_eeg_successful.append(lst)   
        
full_data = pd.concat([pd.DataFrame(final_eeg_failed), pd.DataFrame(final_eeg_successful)])

df_target = pd.DataFrame(["0"] * 2747 + ["1"] * 2800)

  
df_theta_F = full_data.iloc[:, 0:81]



X = df_theta_F
y = df_target


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# Standardize features by removing the mean and scaling to unit variance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Create an MLPClassifier model
mlp = MLPClassifier(hidden_layer_sizes=(8, 4),
                    max_iter=1000, random_state=42)


# Train the model on the training data
mlp.fit(X_train, y_train)
 
# Make predictions on the test data
y_pred = mlp.predict(X_test)
 
# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Theta F: {accuracy:.2f}")


# Generate a classification report
class_report = classification_report(y_test, y_pred)
print("Classification Report:\n", class_report)



















