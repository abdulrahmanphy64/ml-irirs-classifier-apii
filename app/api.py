import os
import logging
from model import predict
from flask import Flask, request, jsonify

from utils.validation import validate_features
from utils.errors import InvalidInputError

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/requests.log",
    level = logging.INFO,
    format = "%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("Server Started")

app = Flask(__name__)

@app.route("/predict", methods = ["POST"])
def predict_route():

    try:
        payload = request.get_json(silent=True)
        data = validate_features(payload)

        logging.info(f"Incoming features: {data}")

        result = predict(data)
        logging.info(f"Prediction executed successfully | {result}")

        return jsonify({"prediction" : result})
    
    except InvalidInputError as e:
        logging.warning(f"Validation failed : {e}")
        return jsonify({"error": str(e)}), 400
    
    except Exception as e:
        logging.error(f"Unexpected error : {e}")
        return jsonify({"error" : "Internal server error"}), 500

    

    

if __name__ == "__main__":
    app.run(debug=True)

    




    
