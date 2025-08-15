#!/bin/bash
echo "Starting Kindle Review Sentiment Analysis App..."
echo ""
echo "Make sure you have:"
echo "1. Installed all requirements: pip install -r requirements.txt"
echo "2. Trained the models by running kindle_review.ipynb"
echo ""
read -p "Press Enter to continue..."
echo ""
echo "Launching Streamlit app..."
streamlit run app.py
