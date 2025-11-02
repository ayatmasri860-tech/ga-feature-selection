"""
Flask Backend API for GA Feature Selection System
Modified for PythonAnywhere deployment
"""

from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
import logging

# Import our modules
from data_processor import DataProcessor
from ga_feature_selector import GeneticFeatureSelector
from traditional_methods import TraditionalFeatureSelector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__, static_folder='templates')
CORS(app)

# Configuration - Use absolute paths for PythonAnywhere
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
RESULTS_FOLDER = os.path.join(BASE_DIR, 'results')
TEMPLATES_FOLDER = os.path.join(BASE_DIR, 'templates')
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'json'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['TEMPLATES_FOLDER'] = TEMPLATES_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Create folders if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# Store active sessions
sessions = {}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Serve the main page"""
    return send_from_directory(app.config['TEMPLATES_FOLDER'], 'index.html')


@app.route('/<path:filename>')
def serve_static(filename):
    """Serve static files (CSS, JS)"""
    return send_from_directory(app.config['TEMPLATES_FOLDER'], filename)


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """
    Upload dataset file
    Expected: file, target_column
    Returns: session_id, dataset_info
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        target_column = request.form.get('target_column')
        
        if not target_column:
            return jsonify({'error': 'Target column not specified'}), 400
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Use CSV, Excel, or JSON'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        session_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
        file.save(filepath)
        
        # Process data
        processor = DataProcessor()
        df = processor.load_data(filepath, target_column)
        analysis = processor.analyze_data(df)
        
        # Prepare data
        X_train, X_test, y_train, y_test, feature_names = processor.prepare_data(df)
        
        # Store session
        sessions[session_id] = {
            'filepath': filepath,
            'target_column': target_column,
            'processor': processor,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': feature_names,
            'analysis': analysis,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Session created: {session_id}")
        
        return jsonify({
            'session_id': session_id,
            'dataset_info': {
                'filename': filename,
                'shape': analysis['shape'],
                'num_features': len(feature_names),
                'num_samples': analysis['shape'][0],
                'target_column': target_column,
                'feature_names': feature_names,
                'numeric_features': len(analysis['numeric_features']),
                'categorical_features': len(analysis['categorical_features'])
            }
        }), 200
        
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/run_ga', methods=['POST'])
def run_ga():
    """
    Run genetic algorithm
    Expected: session_id, ga_params (optional)
    Returns: GA results
    """
    try:
        data = request.json
        session_id = data.get('session_id')
        
        if not session_id or session_id not in sessions:
            return jsonify({'error': 'Invalid session'}), 400
        
        session = sessions[session_id]
        
        # GA parameters
        ga_params = data.get('ga_params', {})
        population_size = ga_params.get('population_size', 50)
        generations = ga_params.get('generations', 100)
        mutation_rate = ga_params.get('mutation_rate', 0.1)
        crossover_rate = ga_params.get('crossover_rate', 0.8)
        
        # Initialize GA
        ga = GeneticFeatureSelector(
            population_size=population_size,
            generations=generations,
            mutation_rate=mutation_rate,
            crossover_rate=crossover_rate
        )
        
        logger.info(f"Running GA for session: {session_id}")
        
        # Run evolution
        ga_results = ga.evolve(
            session['X_train'],
            session['y_train'],
            session['feature_names']
        )
        
        # Evaluate on test set
        metrics = ga.evaluate_selected_features(
            session['X_train'],
            session['X_test'],
            session['y_train'],
            session['y_test']
        )
        
        ga_results['metrics'] = metrics
        
        # Store results in session
        sessions[session_id]['ga_results'] = ga_results
        
        logger.info(f"GA complete: {len(ga_results['selected_features'])} features selected")
        
        return jsonify({
            'success': True,
            'results': ga_results
        }), 200
        
    except Exception as e:
        logger.error(f"GA error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/run_traditional', methods=['POST'])
def run_traditional():
    """
    Run traditional feature selection methods
    Expected: session_id, k (optional)
    Returns: Results from all traditional methods
    """
    try:
        data = request.json
        session_id = data.get('session_id')
        k = data.get('k', 10)
        
        if not session_id or session_id not in sessions:
            return jsonify({'error': 'Invalid session'}), 400
        
        session = sessions[session_id]
        
        logger.info(f"Running traditional methods for session: {session_id}")
        
        # Initialize selector
        selector = TraditionalFeatureSelector()
        
        # Run all methods
        results = selector.compare_all_methods(
            session['X_train'],
            session['X_test'],
            session['y_train'],
            session['y_test'],
            session['feature_names'],
            k=k
        )
        
        # Store results in session
        sessions[session_id]['traditional_results'] = results
        
        logger.info(f"Traditional methods complete")
        
        return jsonify({
            'success': True,
            'results': results
        }), 200
        
    except Exception as e:
        logger.error(f"Traditional methods error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/compare', methods=['POST'])
def compare_results():
    """
    Compare GA with traditional methods
    Expected: session_id
    Returns: Comparison data
    """
    try:
        data = request.json
        session_id = data.get('session_id')
        
        if not session_id or session_id not in sessions:
            return jsonify({'error': 'Invalid session'}), 400
        
        session = sessions[session_id]
        
        if 'ga_results' not in session or 'traditional_results' not in session:
            return jsonify({'error': 'Run both GA and traditional methods first'}), 400
        
        # Prepare comparison data
        ga_results = session['ga_results']
        trad_results = session['traditional_results']
        
        comparison = {
            'ga': {
                'method': 'Genetic Algorithm',
                'num_features': ga_results['num_features'],
                'accuracy': ga_results['metrics']['accuracy'],
                'f1_score': ga_results['metrics']['f1_score'],
                'elapsed_time': ga_results['elapsed_time'],
                'selected_features': ga_results['selected_features']
            },
            'traditional': {}
        }
        
        for method_name, method_data in trad_results.items():
            if 'error' not in method_data and 'metrics' in method_data:
                comparison['traditional'][method_name] = {
                    'method': method_data['method'],
                    'num_features': method_data['num_features'],
                    'accuracy': method_data['metrics']['accuracy'],
                    'f1_score': method_data['metrics']['f1_score'],
                    'elapsed_time': method_data['elapsed_time'],
                    'selected_features': method_data['selected_features']
                }
        
        return jsonify({
            'success': True,
            'comparison': comparison,
            'total_features': len(session['feature_names'])
        }), 200
        
    except Exception as e:
        logger.error(f"Comparison error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/export_results', methods=['POST'])
def export_results():
    """
    Export results to JSON file
    Expected: session_id
    Returns: File path
    """
    try:
        data = request.json
        session_id = data.get('session_id')
        
        if not session_id or session_id not in sessions:
            return jsonify({'error': 'Invalid session'}), 400
        
        session = sessions[session_id]
        
        # Prepare export data
        export_data = {
            'session_id': session_id,
            'timestamp': session['timestamp'],
            'dataset_info': {
                'target_column': session['target_column'],
                'num_features': len(session['feature_names']),
                'feature_names': session['feature_names']
            }
        }
        
        if 'ga_results' in session:
            export_data['ga_results'] = session['ga_results']
        
        if 'traditional_results' in session:
            export_data['traditional_results'] = session['traditional_results']
        
        # Save to file
        result_filename = f"results_{session_id}.json"
        result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
        
        with open(result_path, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        logger.info(f"Results exported: {result_filename}")
        
        return jsonify({
            'success': True,
            'filename': result_filename,
            'path': result_path
        }), 200
        
    except Exception as e:
        logger.error(f"Export error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    """List all active sessions"""
    session_list = [
        {
            'session_id': sid,
            'timestamp': session['timestamp'],
            'num_features': len(session['feature_names'])
        }
        for sid, session in sessions.items()
    ]
    return jsonify({'sessions': session_list}), 200