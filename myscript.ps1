# myscript.ps1
# -------------------------
# 1) go to your project folder (update this path if different)
cd "C:\Users\Sneha\Downloads\comparative-respiratory_project_fixed"

# 2) activate virtual environment (Windows)
# If your venv folder is named differently or is in a different location, change the path.
.\venv\Scripts\Activate

# 3) install needed Python packages (only run these once; uncomment if already installed)
 pip install streamlit
 pip install plotly
 pip install pandas
 pip install librosa
 pip install pydub
 pip install scikit-learn

# 4) (optional) sanity-check: print that plotly import works using Python
python -c ""

# 5) run the Streamlit app (this keeps running until you stop it)
streamlit run app.py

# End of script