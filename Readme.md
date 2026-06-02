# Sentiment Analysis of Amazon Reviews Using Naive Bayes Classification

## Project Overview

The project was a Masters dissertation focusing on Naive Bayes classification for sentiment Analysis. The aim of the project was to explore how machine learning techniques can be applied to Amazon customer reviews.

Project Objective:  
To evaluate the effectiveness of a Multinomial Naive Bayes classifier for sentiment analysis of Amazon customer reviews using TF-IDF feature extraction and text preprocessing techniques.

## Dataset

The dataset used in this project is a publicly available data set of Amazon reviews which contains product ratings, reviews, and metadata of the product advertised. The data is accessible online on the Kaggle website, and contains 1,465 reviews across multiple product categories.
Dataset sourced from Kaggle under the CC BY-NC-SA 4.0 licence. Original dataset available at:
[https://www.kaggle.com/datasets/karkavelrajaj/amazon-sales-dataset](https://www.kaggle.com/datasets/karkavelrajaj/amazon-sales-dataset) 

## Repository Structure

* img/confusion\_matrix.png
* amazon.csv
* processed_reviews.csv
* README.md  
* requirements.txt  
* sentiment\_analysis.py  


## Technologies Used

* Python  
* Matplotlib  
* NLTK  
* Scikit-learn  
* Pandas

## Methodology

1. Data preprocessing  
2. Tokenization   
3. Sentiment Labeling and Random Upsampling  
4. TF-IDF Feature Extraction  
5. Model Training using Multinomial Naive Bayes  
6. Model Evaluation and Cross Validation

## Model Performance

| Metric | Result |
| :---- | :---- |
| Accuracy | 78% |
| Macro F1-Score | 0.47 |
| Cross Validation Accuracy | 0.762 ± 0.003 |
| Cross Validation Macro-F1 | 0.299 ± 0.008 |

## Model Evaluation

The confusion matrix shows strong performance on positive sentiment classification, while neutral and negative reviews were more frequently misclassified due to class imbalance.

![Confusion Matrix](img/confusion_matrix.png)

## Results

* Achieved 78–79% classification accuracy.  
* Strong performance on positive sentiment classification.  
* Weaker performance on negative and neutral sentiment classes.  
* Macro-F1 score highlighted the impact of class imbalance.  
* TF-IDF and Naive Bayes effectively captured strong sentiment polarity but struggled with nuanced language.

## What I Learned:

This project demonstrated the importance of selecting appropriate evaluation metrics when assessing machine learning models. Although the classifier achieved nearly 79% accuracy, the substantially lower Macro-F1 score revealed weaknesses in minority class prediction. The project highlighted the challenges of class imbalance, feature engineering, and evaluating model performance beyond accuracy alone.

## Skills Demonstrated:

* Data Cleaning  
* Natural Language Processing (NLP)  
* Feature Engineering  
* TF-IDF Vectorization  
* Classification Modelling  
* Model Evaluation  
* Data Visualisation  
* Python  
* Scikit-learn