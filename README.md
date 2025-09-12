# ✈️ SkyRisk: Aircraft Accident Severity Risk Predictor  

SkyRisk is a **Streamlit-based machine learning app** that predicts the **severity of aircraft accidents** (Low / Medium / High risk).  
It uses a trained ML pipeline and presents results in a **boarding-pass style UI** for a modern and engaging experience.  

---

## 🌟 Features  

- 🔍 Predicts accident severity class (**Low, Medium, High**)  
- 🎫 Boarding-pass style result display (different PNG shown for each severity)  
- 📊 Class probabilities with progress bars  
- ⚠️ Special flag if **High risk probability > 0.25**  
- ☁️ Deployable to Streamlit Cloud / HuggingFace Spaces  

---

## 📂 Project Structure  
├── app.py                     # Main Streamlit app
├── requirements.txt           # Dependencies
├── target_label_encoder.joblib # Label encoder
├── Low Risk.png               # Boarding pass for Low risk
├── Medium Risk.png            # Boarding pass for Medium risk
├── High Risk.png              # Boarding pass for High risk
├── BG.png                     # Background image
└── README.md                  # Project documentation



⚠️ Note: The ML model (`severity_pipeline.pkl`) and dataset are large files and **not included** in the repo.  
They are downloaded from Google Drive when running the app.  

---

## 📥 Download Model  

The trained model is hosted on Google Drive:  

👉 [Download severity_pipeline.pkl](https://drive.google.com/file/d/1pt1cBg0N-5ROrGEyFkVkU9IPgwzKeHeN/view?usp=drive_link)  

In the app, this is automatically downloaded using `gdown` if not found locally.  

---

## ⚙️ Installation  

# 1. Clone repository and change directory
git clone https://github.com/Prajakta713/Predicting-Aviation-Accident-Severity-for-Disaster-Management-in-the-Era-of-Climate-Change.git
cd Predicting-Aviation-Accident-Severity-for-Disaster-Management-in-the-Era-of-Climate-Change

# 2. Create & activate a virtual environment
python -m venv venv
# Windows (cmd):
venv\Scripts\activate
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download trained model (one-time)
# Install gdown if you don't have it:
pip install gdown
# Download model from Google Drive (do this inside repo root)
gdown "https://drive.google.com/uc?id=1pt1cBg0N-5ROrGEyFkVkU9IPgwzKeHeN" -O severity_pipeline.pkl

# 5. Run the Streamlit app
streamlit run app.py
Open http://localhost:8501 in your browser after running the last command.
