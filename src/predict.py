import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/house_price_model.pkl")

# New house details
new_house = pd.DataFrame([{
    "MedInc": 5.0,
    "HouseAge": 25.0,
    "AveRooms": 6.0,
    "AveBedrms": 1.0,
    "Population": 1000.0,
    "AveOccup": 3.0,
    "Latitude": 34.0,
    "Longitude": -118.0
}])

# Predict house price
prediction = model.predict(new_house)

print("Predicted House Price:", prediction[0])
print("Approximate Price in Dollars:", prediction[0] * 100000)