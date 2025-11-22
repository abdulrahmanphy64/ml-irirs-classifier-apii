🌱 Iris Classifier API

A lightweight ML prediction API built with Flask, using a trained Iris classification model (Scikit-Learn).

The API accepts 4 numeric features and returns:
    1. predicted class ID
    2. predicted class name
    3. confidence score
    4. full probability distribution

This project demonstrates:
✔ ML model training → saving → loading
✔ production-style input validation
✔ proper error handling
✔ structured, modular API design
✔ request logging
✔ separation of concerns (utils/, models/, app/)

Request Body Example

{
  "features": [5.1, 3.5, 1.4, 0.2]
}

Successful Response Example

{
  "prediction": {
    "class_id": 0,
    "class_name": "setosa",
    "confidence": 0.98,
    "probability": [0.98, 0.01, 0.01]
  }
}

Error Response Example

{
  "error": "Features length must be 4"
}
