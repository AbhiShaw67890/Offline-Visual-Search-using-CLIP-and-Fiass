# 🔍 Offline Visual Search using CLIP and Fiass

A lightning-fast, privacy-first local image search engine. This tool allows you to search through thousands of images on your computer using natural language queries (e.g., "a boy playing football" or "a red car in the snow") instead of relying on file names.

It uses OpenAI's CLIP model to understand the visual content of your images and a FAISS vector database to retrieve matches in milliseconds.

## ✨ Features

* **Natural Language Search:** Find images using descriptive text.
* **100% Offline & Private:** All processing and searching happen locally on your machine.
* **GPU Accelerated:** Scans and indexes thousands of images in minutes (e.g., 2,000 images in 5 mins on an RTX 4050).
* **Interactive Web UI:** Clean, customizable interface built with Streamlit.
* **Native OS Integration:** Open the exact folder location of any image directly from your web browser (supports Windows, macOS, and Linux).

## 🛠️ Prerequisites

* **Python:** 3.8 or higher installed on your system.
* **Hardware:** An NVIDIA GPU (like the RTX 1650 or 3050) is highly recommended for faster indexing, but it will seamlessly fall back to the CPU if no GPU is detected.
* **Git:** Required to install the OpenAI CLIP model directly from its repository.

## 🚀 Installation

### Step 1: Clone or Download the Repository

```bash
git clone github.com/AbhiShaw67890/Offline-Visual-Search-using-CLIP-and-Fiass
cd Offline-Visual-Search-using-CLIP-and-Fiass
```

### Step 2: Create a Virtual Environment

It is best practice to use a virtual environment to keep your project dependencies isolated. Open your terminal or command prompt in the project folder and run:

**On Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4: Install Dependencies & GPU Support

With your virtual environment activated, install the base requirements first:

```bash
pip install -r requirements.txt
```

**Windows GPU Setup (For NVIDIA Users):**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```
**CPU Only / macOS (No NVIDIA GPU)**

```Bash
pip install torch torchvision torchaudio
```

## ⚙️ Configuration

Before running the application, make sure a `.config` file exists in the project directory. If it doesn’t, create a file named exactly `.config` in the same folder as your Python scripts and add the following lines:

```ini
ROOT_DIRS=C:\Users\YourName\Pictures,D:\Wallpapers   # for windows 
ROOT_DIRS=/home/UserName/Pircture,/mnt/data/pictures # for linux and MacOS
INDEX_FILE=image_features.index
PATHS_FILE=image_paths.json
```

* **`ROOT_DIRS`**: A comma-separated list of the absolute paths to the folders you want to scan.
* **`INDEX_FILE`**: The name of the database file that will be generated.
* **`PATHS_FILE`**: The name of the JSON file that will store your image file paths.

## 🏃‍♂️ How to Use

### 1. Build the Image Index

First, the AI needs to scan your folders and memorize your images. It supports `.jpg`, `.jpeg`, `.png`, `.webp`, and `.bmp` files. Make sure your virtual environment is active and run:

```bash
python build_index.py
```

*You will see a progress bar. Once finished, it will create the `image_features.index` and `image_paths.json` files in your folder.*

### 2. Launch the Search App

Once the index is built, start the user interface by running:

```bash
streamlit run app.py
```

This will automatically open the search app in a new tab in your web browser.

### 3. Start Searching!

* Type a description into the search bar (e.g., "a cat sitting on a couch").
* Adjust the **Similarity score range** in the sidebar if you are getting too many or too few results.
* Click **🔍 Preview** to view the full resolution and path, or **📂 Folder** to open the image directly in your computer's native file manager.
