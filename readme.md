# AI-Driven Urban Mobility & Car Recommendation System (BD Context)

This project implements a machine learning pipeline using `scikit-learn` to solve urban transportation bottlenecks (like high driver cancellations) and optimize vehicle selection based on Bangladesh's infrastructure realities (e.g., Dhaka gridlock and monsoons).

## Project Summary
* Extracted and processed spatial coordinates and temporal data from raw ride-hailing datasets to map Dhaka's specific congestion zones and high-cancellation risk factors.
* Developed a machine learning classification model using `scikit-learn` to predict and preemptively filter out driver cancellations based on local payment and destination preferences.
* Programmed a recommendation system combining content-based and collaborative filtering to match buyers with the ideal vehicle based on local road conditions (waterlogging, gridlock) and budget.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the pipeline: `python main.py`