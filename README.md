# Traffy Fondue Complaint Resolution Prediction Pipeline

This project contains the data processing, feature engineering, and modeling pipeline used to predict the duration (operational bucket) of road-related complaints in Bangkok using the Traffy Fondue platform dataset.

## File Overview

### 1. `download_all_data.py`
This script automates the retrieval of monthly dataset files from URLs specified in `bangkok_monthly.csv`.
* **Functionality:** Iterates through the provided URLs, fetches the CSV data, and combines them into a single master dataset (`bangkok_combined.csv`).
* **Usage:** Run this first on the bangkok_monthly downloaded from the traffy fondue open data.

### 2. `clean_data.py`
This script processes the raw `bangkok_combined.csv` to prepare it for analysis and modeling.
* **Key Operations:**
    * Filters for Bangkok data only.
    * Cleans and standardizes columns (timestamps, state, types).
    * Handles missing values and filters out incomplete or reopened issues.
    * Feature Engineering: Calculates log duration, converts minutes to hours/days, and creates a rough location feature.
* **Output:** Generates `bangkok_combined_cleaned_with_ticket_id.csv`.

### 3. `road_category_model.py`
The core modeling pipeline that generates insights from the cleaned data.
* **Key Components:**
    * **Text Embedding:** Uses WangchanBERTa to generate 768-dimensional embeddings for complaint comments.
    * **Subtype Feature:** Fine-tunes a secondary WangchanBERTa model to classify complaints into operational subcategories (e.g., Pothole, Obstruction) and uses LLM-based labeling for training.
    * **Feature Engineering:** Creates organization-based features (referral counts) and target-encoded location features.
    * **Modeling:** Implements a CatBoostClassifier to predict the complaint duration bucket (0-33%, 33-66%, 66-100%).
* **Metrics:** Outputs a `classification_report` and a confusion matrix visualization to evaluate model performance.
* **NOTE**: Enter your typhoon API key in the file for the script to run properly.

## Pipeline Workflow
1.  **Data Acquisition:** Run `python download_all_data.py`.
2.  **Data Cleaning:** Run `python clean_data.py`.
3.  **Modeling:** Run `python road_category_model.py `.
    * *Note:* Ensure you have a GPU enabled for model training and inference. The pipeline is configured to automatically utilize `cuda` if available.