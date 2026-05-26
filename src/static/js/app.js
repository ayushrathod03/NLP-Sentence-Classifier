// Global variables
let lossChart = null;
let accChart = null;
let datasetStats = null;
const classColors = {
    tech: '#2e5f7a',       // Oxford Blue
    sports: '#3e6b48',     // Sage Forest
    finance: '#9e672a',    // Antique Bronze
    health: '#8c3a4c'      // Crimson Rose
};

document.addEventListener('DOMContentLoaded', () => {
    initUI();
    loadDatasetStats();
});

// Initialize UI listeners
function initUI() {
    // Sliders dynamic display
    const lrSlider = document.getElementById('learning_rate');
    const lrVal = document.getElementById('lr-val');
    lrSlider.addEventListener('input', (e) => {
        lrVal.textContent = e.target.value;
    });

    const wdSlider = document.getElementById('weight_decay');
    const wdVal = document.getElementById('wd-val');
    wdSlider.addEventListener('input', (e) => {
        wdVal.textContent = e.target.value;
    });

    // Toggle hidden dimension parameter based on model selection
    const modelSelect = document.getElementById('model_type');
    const hiddenDimInput = document.getElementById('hidden_dim');
    modelSelect.addEventListener('change', (e) => {
        if (e.target.value === 'mlp') {
            hiddenDimInput.removeAttribute('disabled');
        } else {
            hiddenDimInput.setAttribute('disabled', 'true');
        }
    });

    // Form submission for training
    const trainForm = document.getElementById('train-form');
    trainForm.addEventListener('submit', handleTrainSubmit);

    // Predict button listener
    const predictBtn = document.getElementById('predict-btn');
    predictBtn.addEventListener('click', handlePrediction);
    
    const sentenceInput = document.getElementById('sentence-input');
    sentenceInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            handlePrediction();
        }
    });
}

// Fetch dataset stats from server
async function loadDatasetStats() {
    try {
        const response = await fetch('/api/dataset/info');
        if (!response.ok) throw new Error('Failed to load dataset details.');
        
        datasetStats = await response.json();
        
        // Update stats widgets
        document.getElementById('total-samples-val').textContent = datasetStats.total_samples;
        
        // Draw class distribution progress bars
        const distContainer = document.getElementById('dist-bars-container');
        distContainer.innerHTML = '';
        
        const total = datasetStats.total_samples;
        
        Object.entries(datasetStats.class_distribution).forEach(([cls, count]) => {
            const pct = ((count / total) * 100).toFixed(1);
            
            const row = document.createElement('div');
            row.className = 'dist-row';
            row.innerHTML = `
                <span class="dist-label">${cls}</span>
                <div class="dist-progress-bg">
                    <div class="dist-progress-fill" style="width: ${pct}%; background-color: ${classColors[cls] || '#ccc'}"></div>
                </div>
                <span class="dist-val">${count}</span>
            `;
            distContainer.appendChild(row);
        });

        // Setup sample tabs
        const tabsContainer = document.getElementById('sample-tabs-container');
        tabsContainer.innerHTML = '';
        
        Object.keys(datasetStats.samples).forEach((cls, idx) => {
            const btn = document.createElement('button');
            btn.className = `tab-btn ${idx === 0 ? 'active ' + cls : ''}`;
            btn.textContent = cls;
            btn.dataset.class = cls;
            btn.addEventListener('click', (e) => {
                // Remove active classes
                document.querySelectorAll('.tab-btn').forEach(b => {
                    b.className = 'tab-btn';
                });
                btn.className = `tab-btn active ${cls}`;
                showSamplesForClass(cls);
            });
            tabsContainer.appendChild(btn);
        });
        
        // Show first class samples on load
        const firstClass = Object.keys(datasetStats.samples)[0];
        if (firstClass) showSamplesForClass(firstClass);

    } catch (err) {
        console.error(err);
        document.getElementById('total-samples-val').textContent = 'Error';
    }
}

// Show examples of dataset sentences based on selected tag
function showSamplesForClass(cls) {
    const viewer = document.getElementById('sample-viewer-text');
    if (!datasetStats || !datasetStats.samples[cls]) return;
    
    viewer.innerHTML = '';
    datasetStats.samples[cls].forEach(sample => {
        const item = document.createElement('div');
        item.className = 'sample-item';
        item.innerHTML = `<i class="fa-solid fa-quote-left" style="color: ${classColors[cls]}; font-size: 0.8rem; margin-right: 0.5rem;"></i> ${sample}`;
        viewer.appendChild(item);
    });
}

// Handle running training loop
async function handleTrainSubmit(e) {
    e.preventDefault();
    
    const trainBtn = document.getElementById('train-btn');
    const placeholder = document.getElementById('visualizer-placeholder');
    const chartsContainer = document.getElementById('charts-container');
    const overallAccBox = document.getElementById('overall-acc-box');
    const modelStatus = document.getElementById('model-status');
    const sentenceInput = document.getElementById('sentence-input');
    const predictBtn = document.getElementById('predict-btn');
    
    // UI state loading
    trainBtn.disabled = true;
    trainBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Training Model...';
    placeholder.innerHTML = `
        <div class="placeholder-icon"><i class="fa-solid fa-microchip fa-bounce" style="color: var(--primary);"></i></div>
        <p>Running PyTorch training loop on CPU... Processing forward & backward passes, computing losses, and optimizing weights.</p>
    `;
    placeholder.style.display = 'flex';
    chartsContainer.style.display = 'none';
    overallAccBox.style.display = 'none';
    
    // Set status to training
    modelStatus.innerHTML = '<span class="dot yellow"></span><span class="status-text">Training...</span>';

    // Build payload
    const formData = new FormData(e.target);
    const payload = {
        model_type: formData.get('model_type'),
        vectorization_method: formData.get('vectorization_method'),
        epochs: parseInt(formData.get('epochs')),
        learning_rate: parseFloat(formData.get('learning_rate')),
        weight_decay: parseFloat(formData.get('weight_decay')),
        optimizer: formData.get('optimizer'),
        hidden_dim: parseInt(formData.get('hidden_dim')) || 32,
        split_ratio: 0.8
    };

    try {
        const response = await fetch('/api/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.detail || 'Training failed.');
        }

        const result = await response.json();
        
        // Hide placeholder and show charts
        placeholder.style.display = 'none';
        chartsContainer.style.display = 'flex';
        
        // Display Accuracy metric
        overallAccBox.style.display = 'flex';
        const finalAccuracyPct = (result.metrics.accuracy * 100).toFixed(2);
        document.getElementById('final-accuracy-val').textContent = `${finalAccuracyPct}%`;
        document.getElementById('vocab-size-val').textContent = result.vocab_size;

        // Render Charts
        renderCharts(result.history);
        
        // Update Model trained status
        modelStatus.innerHTML = '<span class="dot green"></span><span class="status-text">Model Ready</span>';
        
        // Unlock playground
        sentenceInput.removeAttribute('disabled');
        predictBtn.removeAttribute('disabled');
        document.getElementById('prediction-placeholder').style.display = 'none';
        document.getElementById('prediction-bars-list').style.display = 'flex';
        
        // Populate prediction bars with empty/initial stats
        initPredictionBars();
        
        // Handle parameter weights explainer display
        const explainerSection = document.getElementById('explainer-section');
        if (payload.model_type === 'softmax_regression' && result.feature_importance) {
            explainerSection.style.display = 'flex';
            populateExplainerGrid(result.feature_importance);
        } else {
            explainerSection.style.display = 'none';
        }

    } catch (err) {
        console.error(err);
        modelStatus.innerHTML = '<span class="dot red"></span><span class="status-text">Training Failed</span>';
        placeholder.innerHTML = `
            <div class="placeholder-icon" style="color: var(--danger);"><i class="fa-solid fa-circle-exclamation"></i></div>
            <p style="color: var(--danger);">Error: ${err.message}</p>
        `;
    } finally {
        trainBtn.disabled = false;
        trainBtn.innerHTML = '<i class="fa-solid fa-circle-play"></i> Run Training Loop';
    }
}

// Initialize Prediction Bars to 0%
function initPredictionBars() {
    const list = document.getElementById('prediction-bars-list');
    list.innerHTML = '';
    
    Object.keys(classColors).forEach(cls => {
        const row = document.createElement('div');
        row.className = 'pred-row';
        row.innerHTML = `
            <div class="pred-labels">
                <span class="pred-class">${cls}</span>
                <span class="pred-percent" id="pred-val-${cls}">0.0%</span>
            </div>
            <div class="pred-progress-bg">
                <div class="pred-progress-fill" id="pred-fill-${cls}" style="width: 0%; background-color: ${classColors[cls]}"></div>
            </div>
        `;
        list.appendChild(row);
    });
}

// Render Training Performance charts
function renderCharts(history) {
    const epochs = Array.from({ length: history.train_loss.length }, (_, i) => i + 1);
    
    // Destroy previous charts if existing
    if (lossChart) lossChart.destroy();
    if (accChart) accChart.destroy();
    
    // Custom Chart styling options for Editorial theme
    const commonOptions = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                labels: { color: '#1f2228', font: { family: 'Plus Jakarta Sans', size: 11, weight: '600' } }
            }
        },
        scales: {
            x: {
                grid: { color: 'rgba(31, 34, 40, 0.08)' },
                ticks: { color: '#4a4f59', font: { family: 'JetBrains Mono', size: 10 } },
                title: { display: true, text: 'Epoch', color: '#4a4f59', font: { family: 'Plus Jakarta Sans', size: 11, weight: '600' } }
            },
            y: {
                grid: { color: 'rgba(31, 34, 40, 0.08)' },
                ticks: { color: '#4a4f59', font: { family: 'JetBrains Mono', size: 10 } }
            }
        }
    };
    
    // Loss Chart
    const ctxLoss = document.getElementById('lossChart').getContext('2d');
    lossChart = new Chart(ctxLoss, {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                {
                    label: 'Train Loss',
                    data: history.train_loss,
                    borderColor: '#c05c3e', // Terracotta
                    backgroundColor: 'rgba(192, 92, 62, 0.05)',
                    borderWidth: 2,
                    tension: 0.15,
                    fill: true
                },
                {
                    label: 'Val Loss',
                    data: history.val_loss,
                    borderColor: '#2e5f7a', // Oxford Blue
                    borderWidth: 2,
                    borderDash: [4, 4],
                    tension: 0.15,
                    fill: false
                }
            ]
        },
        options: {
            ...commonOptions,
            plugins: {
                ...commonOptions.plugins,
                title: { display: true, text: 'Cross Entropy Loss', color: '#1f2228', font: { family: 'Lora', size: 14, weight: '700' } }
            }
        }
    });

    // Accuracy Chart
    const ctxAcc = document.getElementById('accChart').getContext('2d');
    accChart = new Chart(ctxAcc, {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                {
                    label: 'Train Acc',
                    data: history.train_acc,
                    borderColor: '#3e6b48', // Sage Forest
                    backgroundColor: 'rgba(62, 107, 72, 0.05)',
                    borderWidth: 2,
                    tension: 0.15,
                    fill: true
                },
                {
                    label: 'Val Acc',
                    data: history.val_acc,
                    borderColor: '#9e672a', // Antique Bronze
                    borderWidth: 2,
                    borderDash: [4, 4],
                    tension: 0.15,
                    fill: false
                }
            ]
        },
        options: {
            ...commonOptions,
            plugins: {
                ...commonOptions.plugins,
                title: { display: true, text: 'Categorization Accuracy', color: '#1f2228', font: { family: 'Lora', size: 14, weight: '700' } }
            }
        }
    });
}

// Handle dynamic predictions in the playground
async function handlePrediction() {
    const input = document.getElementById('sentence-input');
    const text = input.value.trim();
    if (!text) return;
    
    const predictBtn = document.getElementById('predict-btn');
    predictBtn.disabled = true;
    predictBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i>';
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });
        
        if (!response.ok) throw new Error('Prediction API failed.');
        
        const data = await response.json();
        
        // Update horizontal progress bars
        data.predictions.forEach(pred => {
            const cls = pred.class;
            const prob = pred.probability;
            const pct = (prob * 100).toFixed(1);
            
            const fill = document.getElementById(`pred-fill-${cls}`);
            const val = document.getElementById(`pred-val-${cls}`);
            
            if (fill && val) {
                fill.style.width = `${pct}%`;
                val.textContent = `${pct}%`;
            }
        });
        
    } catch (err) {
        console.error(err);
    } finally {
        predictBtn.disabled = false;
        predictBtn.innerHTML = 'Predict <i class="fa-solid fa-chevron-right"></i>';
    }
}

// Populate grid with top parameters weights for Softmax Regression explanation
function populateExplainerGrid(importance) {
    const grid = document.getElementById('explainer-grid');
    grid.innerHTML = '';
    
    Object.entries(importance).forEach(([cls, weights]) => {
        const col = document.createElement('div');
        col.className = `explainer-column ${cls}`;
        
        // Positive Weights
        let posHTML = '';
        weights.top_positive.forEach(([word, weight]) => {
            posHTML += `
                <div class="weight-tag positive">
                    <span>${word}</span>
                    <span class="weight-val">+${weight.toFixed(3)}</span>
                </div>
            `;
        });
        
        // Negative Weights
        let negHTML = '';
        weights.top_negative.forEach(([word, weight]) => {
            negHTML += `
                <div class="weight-tag negative">
                    <span>${word}</span>
                    <span class="weight-val">${weight.toFixed(3)}</span>
                </div>
            `;
        });
        
        col.innerHTML = `
            <h3 class="explainer-col-header">${cls}</h3>
            
            <div class="weights-section">
                <h4>Positive Features (Triggers)</h4>
                <div class="weights-list">
                    ${posHTML || '<div class="help-text">None</div>'}
                </div>
            </div>
            
            <div class="weights-section">
                <h4>Negative Features (Inhibitors)</h4>
                <div class="weights-list">
                    ${negHTML || '<div class="help-text">None</div>'}
                </div>
            </div>
        `;
        
        grid.appendChild(col);
    });
}
