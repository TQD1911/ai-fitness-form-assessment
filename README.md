# ai-fitness-form-assessment
Real-time AI-based fitness form assessment and correction using human pose estimation, temporal motion analysis, and deep learning.

# Running
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

# Auto write requirements
pip install pipreqs
pipreqs . --force --ignore .venv