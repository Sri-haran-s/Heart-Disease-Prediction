# HeartCare AI - Heart Disease Prediction System

## Overview

HeartCare AI is a web-based application developed using Machine Learning and Deep Learning to demonstrate heart disease risk prediction and medical image classification.

The application allows users to enter health-related parameters or upload medical images to obtain model-based predictions. It also provides a personalized dashboard where users can view their previous predictions and download reports.

The main objective of this project is to explore the integration of artificial intelligence with healthcare applications and build an end-to-end system that connects trained machine learning models with a user-friendly web interface.

## Features

- Heart disease risk prediction using Machine Learning.
- Medical image classification using a Convolutional Neural Network (CNN).
- User registration and secure login.
- Interactive user dashboard.
- Prediction history management.
- Downloadable prediction reports.
- Image preprocessing using OpenCV.
- Database integration for storing user information and prediction records.
- Integration of pre-trained models with a Flask web application.

## Technology Stack

| Category | Technologies |
| --- | --- |
| Programming Language | Python |
| Backend Framework | Flask |
| Frontend | HTML, CSS, JavaScript |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Image Processing | OpenCV |
| Numerical Computing | NumPy |
| Database | SQLite |
| Authentication | Flask-Login |
| Model Serialization | Joblib |
| Development Environment | Visual Studio Code |

## Machine Learning and Deep Learning

### Heart Disease Risk Prediction

The application uses a Random Forest model to generate heart disease risk predictions based on structured health-related input parameters.

Random Forest is an ensemble learning algorithm that combines multiple decision trees to generate predictions.

### Medical Image Classification

A Convolutional Neural Network (CNN) is used to classify uploaded medical images into two categories:

- Normal
- Sick

The uploaded images are preprocessed using OpenCV before being passed to the trained CNN model for classification.

Both models are integrated into the Flask backend to generate predictions through the web interface.

## Application Workflow

1. The user creates an account or logs into the application.
2. The user selects either heart disease risk prediction or medical image classification.
3. The user enters the required health parameters or uploads a medical image.
4. The backend processes and prepares the input data.
5. The corresponding trained model generates a prediction.
6. The prediction result is displayed through the web interface.
7. The prediction record is stored in the database for future reference.

## Project Structure

```text
HEART-DISEASE/
|
|-- CNN.model/           # Trained CNN model
|-- model/
|   |-- model.pkl        # Trained Machine Learning model
|
|-- static/
|   |-- assets/          # Application assets
|   |-- css/             # Stylesheets
|   |-- js/              # JavaScript files
|
|-- templates/           # HTML templates
|
|-- app.py               # Main Flask application
|-- auth.py              # User authentication
|-- database.py          # Database operations
|-- densetrain.py        # Deep Learning training script
|-- imagetest.py         # Image testing script
|-- model.py             # Machine Learning model logic
|-- utils.py             # Utility functions
|-- requirements.txt     # Project dependencies
|-- .gitignore           # Git exclusion rules
|-- README.md            # Project documentation
```

## Installation and Setup

### Prerequisites

- Python 3.10
- Git
- Visual Studio Code or any Python IDE

Python 3.10 is recommended to maintain compatibility with the TensorFlow and Keras versions used in this project.

### 1. Clone the Repository

Clone this repository using Git and navigate to the project directory.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

For Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source venv/bin/activate
```

### 4. Install the Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

### 6. Access the Application

Open your browser and navigate to:

http://127.0.0.1:5000

Register a new account to access the dashboard and prediction features.

## Learning Outcomes

Through the development of this project, I gained practical experience in:

- Integrating Machine Learning and Deep Learning models into web applications.
- Working with Random Forest and Convolutional Neural Networks.
- Performing image preprocessing using OpenCV.
- Developing backend applications using Flask.
- Implementing user authentication and session management.
- Managing application data using SQLite.
- Connecting frontend interfaces with backend prediction logic.
- Structuring and documenting an end-to-end AI application.

## Limitations

- Prediction performance depends on the quality and characteristics of the training data.
- The application has not been clinically validated.
- Training datasets, uploaded images and private user records are excluded from the repository.
- Retraining the models requires access to the appropriate datasets.
- The current dependency configuration was developed for a Windows environment.

## Future Enhancements

- Improve model performance using larger and more diverse datasets.
- Introduce explainable AI techniques such as SHAP and Grad-CAM.
- Add visualizations for prediction history.
- Improve input validation and application security.
- Develop REST APIs for integration with external applications.
- Containerize the application using Docker.
- Deploy the application on a cloud platform.

## Disclaimer

This project was developed for educational and research purposes to demonstrate the application of Machine Learning and Deep Learning in healthcare.

The predictions generated by the application should not be considered medical advice or used as a substitute for professional medical diagnosis or treatment.