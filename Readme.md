
# Neural Network from Scratch
## Planar Data Classification with 1-Hidden Layer

**Note:** This project is a personal implementation of exercises from the **DeepLearning.AI Deep Learning Specialization (Coursera)**.  
The original course materials, datasets, and exercises are property of **DeepLearning.AI / Andrew Ng** and are used here for educational and personal practice purposes only.

---

## Project Overview

This repository contains a deep neural network with 2 layers, implemented from scratch using Python, NumPy, Matplotlib, and scikit-learn.  
The network is designed for binary classification tasks and follows the exercises provided in the DeepLearning.AI course.  

The goal of this project is to practice key concepts of neural networks such as:

- Forward propagation  
- Backward propagation  
- Parameter updates using gradient descent  
- Activation functions (sigmoid, tanh) 

---

## Input Data Visualization

The dataset used is a synthetic “flower” (planar) dataset, with two features (X1, X2) and binary labels (0=red, 1=blue).

![Flor dataset](images/input_image.png)

---

## NN Model Prediction Output

After training the neural network, the model predicts the regions of the dataset and outputs the classification:

![Output dataset](images/output_image.png)

**Output Accuracy:** 90.75%

---

## Repository Structure

- `NN_creation.py` : Utility functions for neural network operations (forward/backward propagation, activation functions, parameter updates, model creation, and prediction).  
- `planar_utils.py` : Functions for generating and visualizing synthetic planar datasets (used in exercises).  
- `main.py` : Example script showing how to train the neural network on a simple dataset.  
- `README.md` : Project overview and instructions. 

---

## Author

**Jordi Moreso Milan**