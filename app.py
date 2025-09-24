import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from textblob import TextBlob
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import streamlit as st
import os
import nltk

# Unduh stopwords NLTK
nltk.download('stopwords')

# **1. Normalisasi Data**
norm = {
    " yg ": " yang ", " gk ": " tidak ", " ga ": " tidak ", " ngga ": " tidak ", " dgn ": " dengan ",
    " pake ": " pakai ", " klo ": " kalau ", " blm ": " belum ", " trs ": " terus ", " spt ": " seperti ",
    " kyk ": " seperti ", " bgt ": " banget ", " sy ": " saya ", " gw ": " saya ", " gua ": " saya ",
    " qt ": " kita ", " sma ": " sama ", " sm ": " sama ", " mantap ": " luar biasa ", " pgn ": " ingin ",
    " pengen ": " ingin ", " duit ": " uang ", " duid ": " uang ", " byk ": " banyak ", " bnyk ": " banyak ",
    " udh ": " sudah ", " lg ": " sedang ", " hrs ": " harus ", " fix ": " tetap ", " kasih ": " memberikan ",
    " terimakasih ": " terima kasih ", " makasih ": " terima kasih ", " pls ": " tolong "
}

def normalisasi(str_text):
    str_text = " " + str_text + " "  # Tambahkan spasi untuk menghindari salah penggantian
    for slang, formal in norm.items():
        str_text = str_text.replace(slang, formal)
    return str_text.strip()

# **2. Preprocessing Data**
factory = StemmerFactory()
stemmer = factory.create_stemmer()
stop_words = set(stopwords.words('indonesian'))

def preprocess_text(text):
    # Normalisasi
    text = normalisasi(text)
    # Hapus stopwords
    text = " ".join(word for word in text.split() if word not in stop_words)
    # Stemming
    text = stemmer.stem(text)
    return text

# Load dataset
file_path = 'unmag.csv'  # Ganti dengan path file Anda
data = pd.read_csv(file_path)

# Normalisasi dan preprocessing
data['cleaned_text'] = data['full_text'].apply(preprocess_text)

# **3. Analisis Sentimen**
polaritas = 0
status = []
total_positif = total_negatif = total_netral = total = 0

for tweet in data['cleaned_text']:
    analysis = TextBlob(tweet)
    polaritas += analysis.polarity

    if analysis.sentiment.polarity > 0.0:
        total_positif += 1
        status.append('Positif')
    elif analysis.sentiment.polarity == 0.0:
        total_netral += 1
        status.append('Netral')
    else:
        total_negatif += 1
        status.append('Negatif')

    total += 1

# Tambahkan kolom hasil analisis sentimen ke dataframe
data['Sentiment'] = status

# **4. Word Cloud**
all_text = " ".join(tweet for tweet in data['cleaned_text'])
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(all_text)

# Simpan Word Cloud ke file
wordcloud_path = "wordcloud.png"
wordcloud.to_file(wordcloud_path)

# **5. Visualisasi Sentimen**
sentiment_data = {
    'Sentiment': ['Positif', 'Netral', 'Negatif'],
    'Count': [total_positif, total_netral, total_negatif]
}
df_sentiment = pd.DataFrame(sentiment_data)

# **6. Streamlit**
st.title("Analisis Sentimen Tweet - Patrick Kluivert")
st.write("Aplikasi ini melakukan analisis sentimen berdasarkan tweet yang telah dikumpulkan.")

# Tampilkan tabel data
st.header("Dataset")
st.dataframe(data)

# Tampilkan hasil analisis sentimen
st.header("Hasil Analisis Sentimen")
st.bar_chart(df_sentiment.set_index('Sentiment')['Count'])

# Tampilkan Word Cloud
st.header("Word Cloud")
if os.path.exists(wordcloud_path):
    st.image(wordcloud_path, caption="Word Cloud dari Tweet")

# Tampilkan distribusi sentimen dalam Pie Chart
st.header("Distribusi Sentimen")
fig, ax = plt.subplots()
ax.pie(
    df_sentiment['Count'],
    labels=df_sentiment['Sentiment'],
    autopct='%1.1f%%',
    startangle=140,
    colors=['green', 'lightblue', 'red']
)
ax.set_title("Distribusi Sentimen")
st.pyplot(fig)

# 7. Kesimpulan
st.write("Sebagian besar tweet bersifat netral. Hal ini menunjukkan bahwa banyak pengguna hanya memberikan informasi atau opini yang tidak condong ke arah positif maupun negatif.")
