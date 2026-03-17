# 🎬 Movie Recommendation System

A content-based movie recommendation system built using Machine Learning and NLP techniques. This project suggests similar movies based on metadata such as genres, keywords, cast, and overview.

---

## 🚀 Features

* Content-based filtering using cosine similarity
* NLP preprocessing (tokenization + stemming)
* Movie recommendations based on similarity
* Poster fetching using TMDB API
* Interactive UI using Streamlit
* Model persistence using Pickle

---

## 🧠 Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* NLTK
* Streamlit
* TMDB API

---

## 📁 Project Structure

```
movie-recommender/
│
├── app.py
├── mrs.py
├── model.pkl
├── tmdb_5000_movies.csv
├── tmdb_5000_credits.csv
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation

1. Clone the repository:

```
git clone https://github.com/your-username/movie-recommender.git
cd movie-recommender
```

2. Create virtual environment:

```
python -m venv venv
venv\Scripts\activate   # Windows
```

3. Install dependencies:

```
pip install -r requirements.txt
```

---

## ▶️ Run the App

```
streamlit run app.py
```

---

## 🔐 Environment Variables

Create a `.env` file and add your TMDB API key:

```
API_KEY=your_tmdb_api_key
```

---

## ⚠️ Note

This product uses the TMDB API but is not endorsed or certified by TMDB.

---

## 📌 Future Improvements

* Add movie ratings and overview
* Improve UI (Netflix-style layout)
* Deploy online
* Add filtering options

---

## 👨‍💻 Author

Abdul Samad
AI And ML Enthusiast
