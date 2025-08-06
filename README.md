# DengueDetectX ViraTrackpro

This repository contains the code for DengueDetectX ViraTrackpro, an LSTM-based deep learning model for dengue severity classification using patient data.
    
## Project Structure
- `preprocessing.py` - Preprocesses the clinical dataset
- `model.py` - Builds the LSTM-based model
- `train.py` - Trains the model and evaluates performance
- `requirements.txt` - Python dependencies

## Dataset
This implementation assumes synthetic clinical data formatted with fields like demographics, symptoms, and lab test results.

## Instructions
1. Install dependencies: `pip install -r requirements.txt`
2. Run training: `python train.py`