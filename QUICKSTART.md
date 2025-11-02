# 🚀 Quick Start Guide

Get the GA Feature Selection System running in **5 minutes**!

## ⚡ Express Setup

### 1. Clone and Setup (2 minutes)

```bash
# Clone repository
git clone https://github.com/ayatmasri860-tech/ga-feature-selection.git
cd ga-feature-selection

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create directories
mkdir uploads results
```

### 2. Start the System (1 minute)

```bash
# Terminal 1: Start Backend
python app.py

# Terminal 2: Start Frontend (optional)
python -m http.server 8000
```

### 3. Open Browser

Navigate to: `http://localhost:8000/templates/index.html`

**That's it!** You're ready to use the system.

---

## 🎯 First Feature Selection (2 minutes)

### Step 1: Prepare Your Data

Your CSV should look like this:
```csv
feature1,feature2,feature3,...,target
1.2,3.4,5.6,...,0
2.3,4.5,6.7,...,1
...
```

### Step 2: Upload & Configure

1. Click **"Choose File"** → Select your CSV
2. Enter **target column name** (e.g., "class", "label", "target")
3. Click **"Upload & Analyze"**

### Step 3: Run GA

1. Adjust parameters (or use defaults):
   - Population: 50
   - Generations: 100
   - Mutation: 0.1
   - Crossover: 0.8

2. Click **"Run Genetic Algorithm"**
3. Wait 30-60 seconds
4. View results!

### Step 4: Compare Methods

1. Set k=10 (number of features)
2. Click **"Run Traditional Methods"**
3. Click **"Generate Comparison"**
4. See which method performs best!

---

## 🎨 Expected Output

### Console Output (Backend)

```
========================================================
GA Feature Selection API Server
========================================================
Server starting on http://localhost:5000
API Documentation:
  POST /api/upload - Upload dataset
  POST /api/run_ga - Run genetic algorithm
  ...
========================================================
 * Running on http://0.0.0.0:5000

INFO:werkzeug:127.0.0.1 - - [30/Oct/2024 14:30:22] "POST /api/upload HTTP/1.1" 200 -
INFO:root:Session created: 20241030_143022_dataset.csv
INFO:root:Running GA for session: 20241030_143022_dataset.csv
INFO:root:Starting evolution: 100 generations
INFO:root:Generation 10/100 | Best Fitness: 0.8523 | Features: 12
INFO:root:Generation 20/100 | Best Fitness: 0.8734 | Features: 10
...
INFO:root:Evolution complete in 45.23s
INFO:root:Best fitness: 0.9012
INFO:root:Selected 8 features
```

### Web Interface Output

**After Upload:**
```
✓ Dataset Loaded Successfully
Filename: brest_cancer.csv
Total Samples: 150
Total Features: 4
Target Column: species
```

**After GA:**
```
✓ Genetic Algorithm Complete

Performance Metrics:
Accuracy: 96.67%
F1 Score: 0.9652
Features Selected: 3
Time: 12.34s

Selected Features:
[petal_length] [petal_width] [sepal_length]

[Evolution Chart showing fitness over generations]
```

---

## ⚙️ Configuration Tips

### For Small Datasets (<1000 samples, <50 features)
```python
population_size = 30
generations = 50
mutation_rate = 0.1
crossover_rate = 0.8
```

### For Medium Datasets (1000-10000 samples, 50-200 features)
```python
population_size = 50
generations = 100
mutation_rate = 0.1
crossover_rate = 0.8
```

### For Large Datasets (>10000 samples, >200 features)
```python
population_size = 100
generations = 150
mutation_rate = 0.05
crossover_rate = 0.85
```

---

## 🐛 Common Issues

### Issue: "ModuleNotFoundError"
**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: "Port 5000 already in use"
**Solution:** Change port in `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)
```

### Issue: "CORS error in browser"
**Solution:** Install flask-cors:
```bash
pip install flask-cors
```

### Issue: "File too large"
**Solution:** Increase limit in `app.py`:
```python
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB
```

### Issue: "Takes too long"
**Solution:** Reduce parameters:
```python
population_size = 20
generations = 30
```

---

## 📊 Benchmark Results

**Test Dataset: Breast Cancer (569 samples, 30 features)**

| Method | Features | Accuracy | Time |
|--------|----------|----------|------|
| Genetic Algorithm | 8 | 96.5% | 45.2s |
| ANOVA F-test | 10 | 95.3% | 0.8s |
| Mutual Information | 10 | 94.7% | 1.2s |
| RFE | 10 | 96.1% | 12.5s |
| Random Forest | 12 | 95.8% | 3.4s |

**Winner:** GA achieves best accuracy with fewer features! 🏆

---

## 🎓 Next Steps

1. **Read Full Documentation**: See `README.md`
2. **Explore API**: Check `API.md` for all endpoints
3. **Customize GA**: Modify `ga_feature_selector.py`
4. **Add Methods**: Extend `traditional_methods.py`

---

## 💡 Pro Tips

1. **Start with small generations** (20-30) to test quickly
2. **Use cross-validation folds = 3** for faster evaluation
3. **Save results** using Export button
4. **Try different k values** for traditional methods
5. **Monitor fitness charts** to check convergence
6. **Compare multiple runs** for robustness

---

## 📞 Need Help?

- **Issues**: Open issue on GitHub
- **Discussions**: Join GitHub Discussions
- **Email**: ayatmasri860@gmail.com

---

## ✅ Verification Checklist

Before considering setup complete:

- [ ] Backend starts without errors
- [ ] Can access web interface
- [ ] Successfully upload dataset
- [ ] GA runs and completes
- [ ] Traditional methods execute
- [ ] Comparison displays correctly
- [ ] Can export results

---

**You're all set! Start selecting optimal features! 🎉**

---

## 🔗 Quick Links

- [Full Documentation](README.md)
- [Git Workflow](GIT_WORKFLOW.md)
- [API Reference](API.md)
- [Contributing Guide](CONTRIBUTING.md)

---