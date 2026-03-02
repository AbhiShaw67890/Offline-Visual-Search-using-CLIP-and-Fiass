# 🔍 Offline Visual Search (CLIP + FAISS)

A fast, 100% private, local image search engine. Find pictures on your computer using natural language (e.g., "a boy playing football") instead of file names.

## 🚀 Quick Start

**1. Clone & Setup**
Requires Python 3.8+ and Git.

```bash
git clone github.com/AbhiShaw67890/Offline-Visual-Search-using-CLIP-and-Fiass
cd Offline-Visual-Search-using-CLIP-and-Fiass

# Create and activate a virtual environment
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate

```

**2. Install Dependencies**

```bash
pip install -r requirements.txt

# For basic/CPU usage:
pip install torch torchvision torchaudio
# (For NVIDIA GPU users, install the CUDA version of PyTorch instead)
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

```

**3. Configuration**
Create a file named `.config` in the project folder and add your image folder paths:

```ini
ROOT_DIRS=C:\Your\Pictures\Path,D:\Another\Path 
INDEX_FILE=image_features.index
PATHS_FILE=image_paths.json

```

**For linux and MacOS Use:** ROOT_DIRS=/home/UserName/Images,/mnt/data/picture/path


**4. Run the App**

```bash
# First, scan your folders and build the database:
python build_index.py

# Next, launch the web UI:
streamlit run app.py

```

Open the provided local URL in your browser to start searching!

## Here are a few screenshots:

<img src="images/Screenshot_1.png" alt="Image 1 description" width="32%">
<img src="images/Screenshot_2.png" alt="Image 2 description" width="32%">
<img src="images/Screenshot_3.png" alt="Image 3 description" width="32%">
