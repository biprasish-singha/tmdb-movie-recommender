\# 🎬 TMDB Movie Recommender



A content-based movie recommendation system that recommends similar movies based on movie content, release year, runtime, and popularity.



The project uses movie metadata collected from \*\*The Movie Database (TMDB)\*\*, applies data cleaning and feature engineering, and builds a TF-IDF-based recommendation model. The model is deployed using Streamlit, allowing users to select a movie and discover five similar movies.



\## 🚀 Live Demo



\*\*Streamlit App:\*\* \[Add your deployed Streamlit URL here]



\## 📌 Project Overview



The objective of this project is to build a movie recommendation system that identifies movies with similar characteristics to a movie selected by the user.



The recommendation system uses a combination of textual and numerical features to calculate a weighted recommendation score.



The project covers the complete machine learning workflow:



\- Data collection using the TMDB API

\- Data cleaning and preprocessing

\- Exploratory data analysis

\- Feature engineering

\- TF-IDF vectorization

\- Model development and evaluation

\- Recommendation ranking

\- Streamlit application development

\- Deployment using Streamlit Community Cloud



\## 📊 Dataset



Movie information was collected from TMDB for the following languages:



\- English

\- Hindi

\- Telugu

\- Tamil

\- Malayalam

\- Kannada



The data collection process uses the TMDB Discover and Movie Details APIs to retrieve movie metadata.



The collected features include:



\- Movie ID

\- Movie title

\- Overview

\- Genres

\- Keywords

\- Release date

\- Popularity

\- Runtime

\- Cast

\- Crew



Only movies with a released status are included in the collected dataset.



\## 🧠 Recommendation Approach



This project implements a content-based movie recommendation system.



Movies are represented using textual tags created from relevant movie metadata. TF-IDF is used to convert the tags into numerical vectors, and cosine similarity is used to measure content similarity between movies.



The final recommendation score combines content similarity with numerical features.



\### Selected Model



The selected model uses the following feature weights:



| Feature | Weight |

|---|---:|

| Content tags | 70% |

| Release year | 15% |

| Runtime | 10% |

| Popularity | 5% |



The selected feature combination was evaluated against alternative model variants using precision, diversity, and catalog coverage.



The final model was selected based on the overall balance of these evaluation metrics.



\## 🛠️ Technologies Used



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- SciPy

\- Matplotlib

\- Seaborn

\- Requests

\- Streamlit

\- TMDB API



\## 📂 Project Structure



```text

Movie Recommender/

│

├── .ipynb\_checkpoints/

├── .streamlit/

│   ├── secrets.toml

│   └── config.toml

│

├── screenshots/

│   ├── input/

│   └── output/

│

├── app.py

├── data\_fetching.ipynb

├── movie\_recommender.ipynb

├── movies\_data.pkl

├── readme.md

├── requirements.txt

├── tfidf\_matrix.pkl

├── tmdb\_movies\_raw.csv

└── .gitignore
```



\### Important Files



| File | Description |

|---|---|

| `app.py` | Streamlit application for movie recommendations |

| `data\\\_fetching.ipynb` | Notebook used to collect movie data from TMDB |

| `movie\\\_recommender.ipynb` | Data preprocessing, feature engineering, model development and evaluation |

| `movies\\\_data.pkl` | Processed movie metadata used by the application |

| `tfidf\\\_matrix.pkl` | TF-IDF matrix used to calculate content similarity |

| `tmdb\\\_movies\\\_raw.csv` | Raw movie dataset collected from TMDB |

| `requirements.txt` | Python dependencies required to run the application |

| `.streamlit/` | Streamlit configuration and local secrets |

| `screenshots/` | Screenshots of the application and project results |





\## ⚙️ Run the Application Locally



\### 1. Clone the repository



```bash

git clone https://github.com/YOUR\\\_USERNAME/tmdb-movie-recommender.git

cd tmdb-movie-recommender

```



\### 2. Create a virtual environment



```bash

python -m venv venv

```



Activate the environment.



\*\*Windows:\*\*



```bash

venv\\\\Scripts\\\\activate

```



\*\*macOS / Linux:\*\*



```bash

source venv/bin/activate

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Configure the TMDB API key



Create the following file:



`.streamlit/secrets.toml`



Add your TMDB API key:



```toml

TMDB\\\_API\\\_KEY = "YOUR\\\_TMDB\\\_API\\\_KEY"

```



The API key is optional for recommendations but is required to display movie posters.



Do not commit `secrets.toml` to GitHub.



\### 5. Run the application



```bash

streamlit run app.py

```



The application will open in your browser.



\## ☁️ Deployment



The application is deployed using Streamlit Community Cloud.



Deployment instructions are available in the project documentation or through the Streamlit Community Cloud deployment guide.



\## 📸 Screenshots



\### Input



The input section contains screenshots of the application before generating recommendations, including the movie selection interface.



!\[Movie selection interface](screenshots/input/input.jpg)



\### Output



The output section contains screenshots showing the recommended movies generated by the model.



!\[Movie recommendations](screenshots/output/output.jpg)



The screenshots demonstrate the application's user interface and the movie recommendations returned by the content-based recommendation system.



\## 🔮 Future Improvements



\- Add language-based movie filtering

\- Allow users to select the number of recommendations

\- Improve recommendation explanations

\- Add genre-based filtering

\- Explore collaborative filtering

\- Improve personalization based on user preferences

\- Add automated model evaluation and testing



\## ⚠️ Disclaimer



This project is developed for educational and portfolio purposes.



Movie recommendations are generated by a machine learning model and are intended for informational and entertainment purposes only.



Movie metadata and posters are provided by TMDB. This project is not affiliated with or endorsed by TMDB.



\## 👤 Owner



\*\*Biprasish Singha\*\*



Data Science \& Machine Learning Enthusiast



\- LinkedIn: \[Your LinkedIn Profile](https://www.linkedin.com/in/biprasish-singha/)

\- GitHub: \[Your GitHub Profile](https://github.com/biprasish-singha)

\- Project: \[TMDB Movie Recommender](https://github.com/biprasish-singha/tmdb-movie-recommender)



This project was developed as part of my journey toward becoming a Data Scientist, demonstrating skills in data collection, data preprocessing, feature engineering, machine learning, model evaluation, and application deployment.

