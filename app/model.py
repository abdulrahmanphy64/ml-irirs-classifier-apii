import os
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")


model = joblib.load(os.path.join(MODEL_DIR, "iris_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "iris_scaler.pkl"))



def preprocess(features):
    
    if not isinstance(features,list):
        raise ValueError("Features must be list")
    
    if len(features) != 4:
        raise ValueError("Iris model requires exactly 4 features.")
    
    for f in features:
        if isinstance(f, bool):
            raise ValueError("Booleans are not allowed")
        if not isinstance(f,(int,float)):
            raise ValueError("Each features must be numeric value.")
    
    arr = np.array(features, dtype=float)
    if np.isnan(arr).any():
        raise ValueError("Array contains Nan Values")
    
    if np.isinf(arr).any():
        raise ValueError("Array contain infinite values")
    

    resarr = arr.reshape(1,4)

    return scaler.transform(resarr)


def predict(features):

    labels = {
        0 : "setosa",
        1 : "versicolor",
        2 : "virginica"
    }

    feature_train = preprocess(features)
    
    result = model.predict(feature_train)

    if (not isinstance(result[0], (int,np.integer))):
        raise ValueError("Model return invalid result")
      
    probability = model.predict_proba(feature_train)

    cls = int(result[0])
    confidence = float(probability[0][cls])
    
    final_result = {
        "class_id" : cls,
        "class_name" : labels[result[0]],
        "confidence" : confidence,
        "probability" : probability[0].tolist()
    }

    return final_result





    

    

    





