// Global variables
let sessionId = null;
let gaResults = null;
let tradResults = null;
const API_URL = 'http://localhost:5000/api';

// Step management
function toggleStep(stepNum) {
    const body = document.getElementById(`step${stepNum}`);
    const toggle = document.getElementById(`toggle${stepNum}`);
    body.classList.toggle('active');
    toggle.textContent = body.classList.contains('active') ? '▼' : '▶';
}

// File upload and dataset handling
async function uploadDataset() {
    const fileInput = document.getElementById('fileInput');
    const targetColumn = document.getElementById('targetColumn').value;
    
    if (!fileInput.files[0]) {
        alert('Please select a file');
        return;
    }
    
    if (!targetColumn) {
        alert('Please enter target column name');
        return;
    }
    
    const loading = document.getElementById('uploadLoading');
    loading.style.display = 'block';
    
    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    formData.append('target_column', targetColumn);
    
    try {
        const response = await fetch(`${API_URL}/upload`, {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.session_id) {
            sessionId = data.session_id;
            displayDatasetInfo(data.dataset_info);
            document.getElementById('runGABtn').disabled = false;
            document.getElementById('runTradBtn').disabled = false;
        } else {
            showError('uploadLoading', data.error || 'Upload failed');
        }
    } catch (error) {
        showError('uploadLoading', error.message);
    }
    
    loading.style.display = 'none';
}

function displayDatasetInfo(info) {
    const html = `
        <div class="success-box">
            <h3>✓ Dataset Loaded Successfully</h3>
            <div class="metric">
                <span class="metric-label">Filename:</span>
                <span class="metric-value">${info.filename}</span>
            </div>
            <div class="metric">
                <span class="metric-label">Total Samples:</span>
                <span class="metric-value">${info.num_samples}</span>
            </div>
            <div class="metric">
                <span class="metric-label">Total Features:</span>
                <span class="metric-value">${info.num_features}</span>
            </div>
            <div class="metric">
                <span class="metric-label">Target Column:</span>
                <span class="metric-value">${info.target_column}</span>
            </div>
        </div>
    `;
    document.getElementById('datasetInfo').innerHTML = html;
}

// Genetic Algorithm functions
async function runGA() {
    const loading = document.getElementById('gaLoading');
    loading.style.display = 'block';
    
    const params = {
        session_id: sessionId,
        ga_params: {
            population_size: parseInt(document.getElementById('populationSize').value),
            generations: parseInt(document.getElementById('generations').value),
            mutation_rate: parseFloat(document.getElementById('mutationRate').value),
            crossover_rate: parseFloat(document.getElementById('crossoverRate').value)
        }
    };
    
    try {
        const response = await fetch(`${API_URL}/run_ga`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(params)
        });
        
        const data = await response.json();
        
        if (data.success) {
            gaResults = data.results;
            displayGAResults(gaResults);
            document.getElementById('compareBtn').disabled = false;
        } else {
            showError('gaLoading', data.error || 'GA failed');
        }
    } catch (error) {
        showError('gaLoading', error.message);
    }
    
    loading.style.display = 'none';
}

function displayGAResults(results) {
    const html = `
        <div class="success-box">
            <h3>✓ Genetic Algorithm Complete</h3>
            <div class="results-grid">
                <div class="result-card">
                    <h3>Performance Metrics</h3>
                    <div class="metric">
                        <span class="metric-label">Accuracy:</span>
                        <span class="metric-value">${(results.metrics.accuracy * 100).toFixed(2)}%</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">F1 Score:</span>
                        <span class="metric-value">${results.metrics.f1_score.toFixed(4)}</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">Features Selected:</span>
                        <span class="metric-value">${results.num_features}</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">Time:</span>
                        <span class="metric-value">${results.elapsed_time.toFixed(2)}s</span>
                    </div>
                </div>
                
                <div class="result-card">
                    <h3>Selected Features</h3>
                    <div class="feature-list">
                        ${results.selected_features.map(f => `<span class="feature-tag">${f}</span>`).join('')}
                    </div>
                </div>
            </div>
            
            <div class="chart-container">
                <canvas id="gaChart"></canvas>
            </div>
        </div>
    `;
    document.getElementById('gaResults').innerHTML = html;
    
    // Draw evolution chart
    drawEvolutionChart(results);
}

function drawEvolutionChart(results) {
    const ctx = document.getElementById('gaChart').getContext('2d');
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: results.fitness_history.map((_, i) => i + 1),
            datasets: [{
                label: 'Best Fitness',
                data: results.fitness_history,
                borderColor: '#667eea',
                backgroundColor: 'rgba(102, 126, 234, 0.1)',
                tension: 0.4
            }, {
                label: 'Average Fitness',
                data: results.avg_fitness_history,
                borderColor: '#764ba2',
                backgroundColor: 'rgba(118, 75, 162, 0.1)',
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: 'Evolution Progress'
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'Generation'
                    }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Fitness'
                    }
                }
            }
        }
    });
}

// Traditional methods functions
async function runTraditional() {
    const loading = document.getElementById('tradLoading');
    loading.style.display = 'block';
    
    const params = {
        session_id: sessionId,
        k: parseInt(document.getElementById('numFeatures').value)
    };
    
    try {
        const response = await fetch(`${API_URL}/run_traditional`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(params)
        });
        
        const data = await response.json();
        
        if (data.success) {
            tradResults = data.results;
            displayTraditionalResults(tradResults);
            document.getElementById('compareBtn').disabled = false;
        } else {
            showError('tradLoading', data.error || 'Traditional methods failed');
        }
    } catch (error) {
        showError('tradLoading', error.message);
    }
    
    loading.style.display = 'none';
}

function displayTraditionalResults(results) {
    let html = '<div class="success-box"><h3>✓ Traditional Methods Complete</h3><div class="results-grid">';
    
    for (const [key, result] of Object.entries(results)) {
        if (!result.error && result.metrics) {
            html += `
                <div class="result-card">
                    <h3>${result.method}</h3>
                    <div class="metric">
                        <span class="metric-label">Accuracy:</span>
                        <span class="metric-value">${(result.metrics.accuracy * 100).toFixed(2)}%</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">F1 Score:</span>
                        <span class="metric-value">${result.metrics.f1_score.toFixed(4)}</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">Features:</span>
                        <span class="metric-value">${result.num_features}</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">Time:</span>
                        <span class="metric-value">${result.elapsed_time.toFixed(2)}s</span>
                    </div>
                </div>
            `;
        }
    }
    
    html += '</div></div>';
    document.getElementById('tradResults').innerHTML = html;
}

// Comparison functions
async function compareResults() {
    try {
        const response = await fetch(`${API_URL}/compare`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({session_id: sessionId})
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayComparison(data.comparison, data.total_features);
            document.getElementById('exportBtn').disabled = false;
        }
    } catch (error) {
        alert('Error: ' + error.message);
    }
}

function displayComparison(comparison, totalFeatures) {
    const allMethods = [comparison.ga, ...Object.values(comparison.traditional)];
    const bestAccuracy = Math.max(...allMethods.map(m => m.accuracy));
    const bestF1 = Math.max(...allMethods.map(m => m.f1_score));
    const fewestFeatures = Math.min(...allMethods.map(m => m.num_features));
    
    let html = `
        <div class="success-box">
            <h3>📊 Comprehensive Comparison</h3>
            <p><strong>Total Features in Dataset:</strong> ${totalFeatures}</p>
            
            <table class="comparison-table">
                <thead>
                    <tr>
                        <th>Method</th>
                        <th>Accuracy</th>
                        <th>F1 Score</th>
                        <th>Features</th>
                        <th>Time (s)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>${comparison.ga.method}</strong></td>
                        <td>${comparison.ga.accuracy === bestAccuracy ? '<span class="best-value">' : ''}${(comparison.ga.accuracy * 100).toFixed(2)}%${comparison.ga.accuracy === bestAccuracy ? '</span>' : ''}</td>
                        <td>${comparison.ga.f1_score === bestF1 ? '<span class="best-value">' : ''}${comparison.ga.f1_score.toFixed(4)}${comparison.ga.f1_score === bestF1 ? '</span>' : ''}</td>
                        <td>${comparison.ga.num_features === fewestFeatures ? '<span class="best-value">' : ''}${comparison.ga.num_features}${comparison.ga.num_features === fewestFeatures ? '</span>' : ''}</td>
                        <td>${comparison.ga.elapsed_time.toFixed(2)}</td>
                    </tr>
    `;
    
    for (const [key, method] of Object.entries(comparison.traditional)) {
        html += `
            <tr>
                <td>${method.method}</td>
                <td>${method.accuracy === bestAccuracy ? '<span class="best-value">' : ''}${(method.accuracy * 100).toFixed(2)}%${method.accuracy === bestAccuracy ? '</span>' : ''}</td>
                <td>${method.f1_score === bestF1 ? '<span class="best-value">' : ''}${method.f1_score.toFixed(4)}${method.f1_score === bestF1 ? '</span>' : ''}</td>
                <td>${method.num_features === fewestFeatures ? '<span class="best-value">' : ''}${method.num_features}${method.num_features === fewestFeatures ? '</span>' : ''}</td>
                <td>${method.elapsed_time.toFixed(2)}</td>
            </tr>
        `;
    }
    
    html += '</tbody></table></div>';
    document.getElementById('comparisonResults').innerHTML = html;
}

// Export functions
async function exportResults() {
    try {
        const response = await fetch(`${API_URL}/export_results`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({session_id: sessionId})
        });
        
        const data = await response.json();
        
        if (data.success) {
            alert('Results exported successfully to: ' + data.filename);
        }
    } catch (error) {
        alert('Export error: ' + error.message);
    }
}

// Utility functions
function showError(loadingId, message) {
    const loading = document.getElementById(loadingId);
    loading.innerHTML = `<div class="error-box">Error: ${message}</div>`;
}

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    console.log('GA Feature Selection System initialized');
});