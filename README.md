# 🧬 Genetic Algorithm Feature Selection System

A comprehensive web-based system for intelligent feature selection using genetic algorithms and traditional statistical methods.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)

## 🎯 Overview

This project solves the practical problem of feature selection in high-dimensional datasets by:
- Using **Genetic Algorithms** to find optimal feature subsets
- Comparing GA results with **traditional statistical methods**
- Providing an **interactive web interface** for easy analysis
- Supporting multiple dataset formats (CSV, Excel, JSON)

### Why Feature Selection?

When working with datasets containing hundreds or thousands of features:
- ❌ **Difficulty** selecting important features
- ❌ **Increased training time** for models
- ❌ **Potential overfitting** issues
- ❌ **Complex model interpretation**

Our solution provides:
- ✅ **Automated feature selection** using evolutionary algorithms
- ✅ **Reduced training time** with fewer features
- ✅ **Better model performance** through optimal selection
- ✅ **Easy comparison** with traditional methods

## 🚀 Features

### Genetic Algorithm Engine
- **Binary chromosome encoding** (1=selected, 0=not selected)
- **Tournament selection** for parent selection
- **Single-point crossover** for genetic recombination
- **Bit-flip mutation** for exploration
- **Elitism** to preserve best solutions
- **Fitness function** balancing accuracy and feature count

### Traditional Methods Implemented
1. **Filter Methods**
   - Pearson Correlation
   - Chi-Squared Test
   - ANOVA F-test
   - Mutual Information

2. **Wrapper Methods**
   - Recursive Feature Elimination (RFE)

3. **Embedded Methods**
   - Lasso (L1 Regularization)
   - Random Forest Feature Importance

### Web Interface
- 📤 **Easy file upload** (CSV, Excel, JSON)
- ⚙️ **Configurable GA parameters**
- 📊 **Real-time evolution visualization**
- 📈 **Comprehensive comparison charts**
- 💾 **Export results** to JSON

## 💻 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Modern web browser

### Step 1: Clone the Repository
```bash
git clone https://github.com/ayatmasri860-tech/ga-feature-selection.git
cd ga-feature-selection
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Create Required Directories
```bash
mkdir uploads results
```

## 🎮 Usage

### Starting the System

1. **Start the Backend API**
```bash
python app.py
```
The API will start on `http://localhost:5000`

2. **Open the Web Interface**
- Open `templates/index.html` in your web browser
- Or serve it using a simple HTTP server:
```bash
python -m http.server 8000
```
Then navigate to `http://localhost:8000`

### Using the Interface

#### Step 1: Upload Dataset
1. Click "Choose File" and select your dataset
2. Enter the name of your target column
3. Click "Upload & Analyze"
4. Review dataset statistics

#### Step 2: Configure Genetic Algorithm
- **Population Size**: Number of chromosomes (default: 50)
- **Generations**: Evolution iterations (default: 100)
- **Mutation Rate**: Probability of gene mutation (default: 0.1)
- **Crossover Rate**: Probability of crossover (default: 0.8)

Click "Run Genetic Algorithm" to start evolution.

#### Step 3: Run Traditional Methods
- Set number of features (k) to select
- Click "Run Traditional Methods"
- System will execute all statistical methods

#### Step 4: Compare Results
- Click "Generate Comparison"
- View comprehensive comparison table
- Best results are highlighted in green
- Export results if needed

## 📁 Project Structure

```
ga-feature-selection/
│
├── data_processor.py          # Data loading and preprocessing
├── ga_feature_selector.py     # Genetic algorithm implementation
├── traditional_methods.py     # Statistical feature selection
├── app.py                     # Flask backend API
└── templates/                    
    ├── index.html            # Web interface
    ├── style.css             # styling
    └── script.js             # to integrate between backend
├── requirements.txt           # Python dependencies
├── README.md                  # This file

├── uploads/                   # Uploaded datasets (created automatically)
├── results/                   # Exported results (created automatically)
```

## 🔬 Methodology

### Genetic Algorithm Process

1. **Initialization**
   - Create random population of chromosomes
   - Each chromosome represents a feature subset

2. **Fitness Evaluation**
   ```
   Fitness = α × Accuracy - (1 - α) × (Features_Selected / Total_Features)
   ```
   - α = 0.99 (balances accuracy vs feature count)
   - Uses cross-validation for robust evaluation

3. **Selection**
   - Tournament selection chooses parents
   - Tournament size: 3 individuals

4. **Crossover**
   - Single-point crossover
   - Rate: 80% (default)

5. **Mutation**
   - Bit-flip mutation
   - Rate: 10% (default)

6. **Elitism**
   - Top 2 individuals preserved each generation

7. **Termination**
   - After specified generations
   - Best solution returned

### Traditional Methods Overview

| Method | Type | Complexity | Speed |
|--------|------|------------|-------|
| Correlation | Filter | O(n·m) | Fast |
| Chi-Squared | Filter | O(n·m) | Fast |
| ANOVA | Filter | O(n·m) | Fast |
| Mutual Info | Filter | O(n·m·log(m)) | Medium |
| RFE | Wrapper | O(n·m²) | Slow |
| Lasso | Embedded | O(n·m²) | Medium |
| Random Forest | Embedded | O(n·m·t) | Medium |

*n = samples, m = features, t = trees*

## 🔌 API Documentation

### Endpoints

#### POST /api/upload
Upload and analyze dataset.

**Request:**
- `file`: Dataset file (multipart/form-data)
- `target_column`: Name of target variable

**Response:**
```json
{
  "session_id": "20241030_143022_dataset.csv",
  "dataset_info": {
    "filename": "dataset.csv",
    "shape": [1000, 51],
    "num_features": 50,
    "num_samples": 1000,
    "target_column": "target"
  }
}
```

#### POST /api/run_ga
Execute genetic algorithm.

**Request:**
```json
{
  "session_id": "session_id_here",
  "ga_params": {
    "population_size": 50,
    "generations": 100,
    "mutation_rate": 0.1,
    "crossover_rate": 0.8
  }
}
```

**Response:**
```json
{
  "success": true,
  "results": {
    "selected_features": ["feature1", "feature3", ...],
    "num_features": 15,
    "metrics": {
      "accuracy": 0.95,
      "f1_score": 0.94
    },
    "elapsed_time": 45.2
  }
}
```

#### POST /api/run_traditional
Run traditional feature selection methods.

**Request:**
```json
{
  "session_id": "session_id_here",
  "k": 10
}
```

#### POST /api/compare
Compare all methods.

**Request:**
```json
{
  "session_id": "session_id_here"
}
```

#### POST /api/export_results
Export results to JSON file.

## 📝 License

This project is licensed under the MIT License - see LICENSE file for details.

## 👥 Authors

- Ayat Al masri - Alaa Eissa 
- Mokdam Alan - Helalah Tarboush 
- Saif Al deen Al kaseer - Jamal Hosaino
- Mahmod Al saleh - Rama Shandoubah

## 🙏 Acknowledgments

- Scikit-learn for ML algorithms
- Flask for web framework
- Chart.js for visualizations
- The genetic algorithms community

## 📧 Contact

For questions or support, please open an issue on GitHub.

## 🔮 Future Enhancements

- [ ] Multi-objective optimization (accuracy + interpretability)
- [ ] Deep learning feature selection
- [ ] Real-time visualization during evolution
- [ ] Support for regression problems
- [ ] Parallel processing for large datasets
- [ ] Docker containerization
- [ ] Cloud deployment options

---


**Happy Feature Selecting! 🧬**
