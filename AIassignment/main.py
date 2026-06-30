import os
import streamlit as st
import numpy as np
import pickle
import cv2

#Model Prediction
def model_prediction(test_image):
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "knnpickle_file")
    model = pickle.load(open(MODEL_PATH, "rb"))
    if test_image is not None:
        image = cv2.imdecode(np.frombuffer(test_image.read(), np.uint8), 1)
        input_arr = cv2.resize(image, (32, 32), interpolation = cv2.INTER_AREA)
        flattened_image = input_arr.flatten()
        input_arr = np.array(flattened_image).reshape(1, -1)
        prediction = model.predict(input_arr)[0]
    return prediction

#Sidebar
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page",["Plant Nutrient Deficiency Recognition"])

#Prediction Page
if(app_mode=="Plant Nutrient Deficiency Recognition"):
    st.header("Plant Nutrient Deficiency Recognition")
    test_image = st.file_uploader("Choose an Image:")
    if(st.button("Show Image")):
        st.image(test_image,width=4,use_column_width=True)
    #Predict button
    if(st.button("Predict")):
        st.snow()
        st.write("Our Prediction")
        result_index = model_prediction(test_image)
        #Reading Labels
        class_name = ['boron', 'calcium', 'healthy', 'iron', 'magnesium', 'manganese', 'potassium', 'sulphur', 'zinc']
        st.success("Model is Predicting it's a {} deficiency".format(class_name[result_index]))