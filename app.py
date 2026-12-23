
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="WasteWise AI", page_icon="♻️")

st.title("WasteWise AI")
st.subheader("Smart Waste Management and Classification System")

st.write("Enter a waste item to identify its category and learn how to dispose of it correctly.")

# Load the dataset
data = pd.read_csv("waste_data.csv")

# Train the machine learning model
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(data["item"], data["category"])

# Disposal suggestions
disposal = {
    "recyclable": "Clean the item and place it in the appropriate recycling bin.",
    "organic": "Put the item in a compost bin.",
    "electronic": "Take the item to an authorised e-waste collection centre.",
    "general": "Place the item in the general waste bin."
}

# Store search history
if "history" not in st.session_state:
    st.session_state.history = []

st.header("Waste Classification")

item = st.text_input("Enter the waste item:")

if st.button("Classify Waste"):
    if item.strip():
        category = model.predict([item])[0]
        suggestion = disposal[category]

        st.success("Waste Category: " + category.title())
        st.write("Disposal Method:", suggestion)

        st.session_state.history.append({
            "Item": item,
            "Category": category.title()
        })

    else:
        st.warning("Please enter a waste item.")

# Display history
st.header("Classification History")

if st.session_state.history:
    history_data = pd.DataFrame(st.session_state.history)
    st.dataframe(history_data)
else:
    st.write("No classification history available.")

# Display statistics
st.header("Waste Statistics")

if st.session_state.history:
    history_data = pd.DataFrame(st.session_state.history)
    counts = history_data["Category"].value_counts()
    st.bar_chart(counts)
else:
    st.write("Statistics will appear after classifying waste items.")

st.info("WasteWise AI supports SDG 12: Responsible Consumption and Production.")

