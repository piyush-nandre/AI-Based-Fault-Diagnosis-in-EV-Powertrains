# 🚗 AI-Based EV Powertrain Monitoring Dashboard

A real-time AI-powered dashboard for Electric Vehicle (EV) powertrain fault diagnosis.
This system analyzes critical EV parameters and predicts potential faults using a trained Machine Learning model, with interactive visualization and downloadable reports.

---

## 📌 Project Overview

The AI-Based EV Powertrain Monitoring System is designed to monitor key electrical and mechanical parameters of an EV powertrain and detect possible faults before failure occurs.

The system:

* Accepts manual or streaming input data
* Processes and scales features
* Predicts fault conditions using ML
* Displays probability graphs
* Generates downloadable PDF diagnostic reports

---

## 🧠 Features

✔ Real-time fault prediction
✔ Manual parameter input via sliders
✔ ML-based classification model
✔ Probability visualization graph
✔ Themed interactive UI (Cyber/Purple/Custom themes)
✔ PDF report generation
✔ Clean and modern dashboard layout

---

## ⚙️ Input Parameters

The system analyzes:

* Motor Temperature
* Vibration
* Battery Voltage
* Battery Current
* Inverter Frequency
* RPM

---

## 🏗 System Architecture

**1. Presentation Layer**

* Streamlit Dashboard UI
* Interactive Controls
* Graph Visualization

**2. Application Layer**

* Data preprocessing
* Feature scaling
* Model inference

**3. ML Layer**

* Trained classification model (.pkl)
* Probability prediction

**4. Reporting Layer**

* Matplotlib visualization
* PDF generation (ReportLab)

---

## 🔄 Project Flow

User Input →
Feature Processing →
Model Prediction →
Probability Calculation →
Result Visualization →
PDF Report Generation

---

## 🛠 Tech Stack

* Python
* Streamlit
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* ReportLab

---

## 📂 Project Structure

```
EV-Monitoring-System/
│
├── app.py
├── model.pkl
├── requirements.txt
├── README.md
└── assets/
```

---

## 🚀 Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/yourusername/ev-monitoring-dashboard.git
cd ev-monitoring-dashboard
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run Application

```bash
streamlit run app.py
```

Open in browser:

```
http://localhost:8501
```

---

## 📊 Model Details

* Type: Classification Model
* Output: Fault Category + Probability
* Saved as: `model.pkl`
* Integrated into Streamlit for real-time inference

---

## 📄 PDF Report

The system generates a downloadable PDF containing:

* Prediction Result
* Fault Probability Breakdown
* Diagnostic Summary

---

## 🎯 Use Cases

* EV predictive maintenance
* Smart fleet monitoring
* Research & academic projects
* AI-based automotive diagnostics

---

## 🔮 Future Improvements

* Live IoT sensor integration
* Cloud deployment
* Historical data analytics
* Advanced deep learning model
* Real-time alert notifications

---

## 👨‍💻 Author

Piyush Nandre



---

