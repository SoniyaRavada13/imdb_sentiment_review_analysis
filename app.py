# import streamlit as st
# import numpy as np
# from tensorflow.keras.datasets import imdb
# from tensorflow.keras.preprocessing.sequence import pad_sequences
# from tensorflow.keras.models import load_model

# vocab_size = 500
# maxlen = 500

# # Load trained model
# model = load_model("simple_rnn_imdb.h5")

# # Word index
# word_index = imdb.get_word_index()
# reverse_word_index = {value: key for key, value in word_index.items()}

# # Encode function
# def encode_review(text):
#     tokens = text.lower().split()
#     encoded = [word_index.get(word, 2) + 3 for word in tokens]
#     return pad_sequences([encoded], maxlen=maxlen)

# # UI
# st.title("🎬 Movie Review Sentiment Analyzer (Simple RNN)")
# review = st.text_area("Enter your movie review:")

# if st.button("Predict"):
#     encoded = encode_review(review)
#     prediction = model.predict(encoded)[0][0]

#     st.write("Score:", prediction)

#     if prediction > 0.5:
#         st.success("✅ Positive Review")
#     else:
#         st.error("❌ Negative Review")
import streamlit as st
import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

vocab_size = 500
maxlen = 500

model = load_model("simple_rnn_imdb.h5")

word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

def encode_review(text):
    tokens = text.lower().split()
    encoded = [word_index.get(word, 2) + 3 for word in tokens]
    return pad_sequences([encoded], maxlen=maxlen)

st.title("🎬 Movie Review Sentiment Analyzer (Simple RNN)")
review = st.text_area("Enter your movie review:")

if st.button("Predict"):
    encoded = encode_review(review)
    prediction = model.predict(encoded)[0][0]
    st.write("Score:", float(prediction))

    if prediction > 0.5:
        st.success("✅ Positive Review")
    else:
        st.error("❌ Negative Review")

